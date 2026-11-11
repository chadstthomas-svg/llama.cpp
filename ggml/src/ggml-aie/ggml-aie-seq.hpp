// ggml-aie-seq.hpp — multi-dispatch sequence builder for the AIE2P NPU.
// Port of FastFlowLM's MIT-licensed npu_sequence/npu_app submission model
// (source: ROCm/FastFlowLM src/include/npu_utils/, MIT License).
//
// Enables: batch multiple kernel dispatches into ONE instruction stream,
// submit once via aiebu-generated ELF module, with runtime BO address
// patching via DDR_PATCH records. This eliminates per-op host-device
// round trips — the root cause of our 10.5 s non-matmul wall time.
//
// Reference: ROCm/FastFlowLM src/include/npu_utils/instr_utils/npu_cmd_*.hpp
#ifndef __GGML_AIE_SEQ_HPP__
#define __GGML_AIE_SEQ_HPP__

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>

// XAIE IO opcode map (from FLM npu_cmd.hpp, MIT)
enum aie_seq_op : uint32_t {
    AIE_IO_WRITE           = 0,
    AIE_IO_BLOCKWRITE      = 1,
    AIE_IO_BLOCKSET        = 2,
    AIE_IO_MASKWRITE       = 3,
    AIE_IO_MASKPOLL        = 4,
    AIE_IO_NOOP            = 5,
    AIE_IO_PREEMPT         = 6,
    AIE_IO_MASKPOLL_BUSY   = 7,
    AIE_IO_LOADPDI         = 8,
    AIE_IO_LOAD_PM_START   = 9,
    AIE_IO_CREATE_SCRATCHPAD = 10,
    AIE_IO_UPDATE_STATE_TABLE = 11,
    AIE_IO_UPDATE_REG      = 12,
    AIE_IO_UPDATE_SCRATCH  = 13,
    AIE_CONFIG_SHIMDMA_BD  = 14,
    AIE_CONFIG_SHIMDMA_DMABUF_BD = 15,
    AIE_IO_CUSTOM_OP_TCT   = 0x80,
    AIE_IO_CUSTOM_OP_DDR_PATCH = 0x81,
};

// ShimDMA BD register address encoding (from FLM npu_cmd_ddr.hpp)
struct aie_bd_addr {
    uint32_t col, row, bd_id;
    uint32_t encode() const {
        return ((col & 0x7f) << 25) | ((row & 0x1f) << 20) |
               (((bd_id << 5) + 4) & 0x1fe0) | 0x1D004;
    }
};

// one BO reference for the sequence
struct aie_seq_bo {
    void * data;
    size_t size;
    uint32_t arg_idx;      // which kernel arg (0-4 → bo0-bo4)
};

// ─── sequence builder ───
// Builds a multi-dispatch instruction stream in FLM's DDR-patch format.
// Submit via aiebu → ELF → xrt::module → xrt::ext::kernel.
class aie_seq_builder {
public:
    aie_seq_builder();

    // SHIMDMA BD descriptor: configure DMA channel for a buffer transfer
    // bd_id: descriptor slot (0-31 per column), col/row: shim tile
    // buffer_length/offset: DMA transfer params
    void bd_write(uint32_t col, uint32_t row, uint32_t bd_id,
                  uint32_t buffer_length, uint32_t buffer_offset,
                  uint32_t packet = 0);

    // DDR patch: fix up a BD's buffer address to point at a runtime BO
    // arg_idx: which kernel arg (0-4), arg_offset: byte offset within that BO
    void ddr_patch(uint32_t col, uint32_t row, uint32_t bd_id,
                   uint32_t arg_idx, uint32_t arg_offset);

    // register write
    void reg_write(uint32_t col, uint32_t row, uint32_t reg_addr, uint32_t value);

    // issue token: launch the dispatch on the DPU queue
    void issue_token(uint32_t col, uint32_t row,
                     uint32_t channel, uint32_t direction, uint32_t pkt_id);

    // TCT wait: block until completion token arrives
    void tct_wait(uint32_t col, uint32_t row,
                  uint32_t channel, uint32_t direction);

    // preemption point
    void preempt(uint32_t level = 0);

    // access the built stream
    const std::vector<uint32_t> & data() const { return seq_; }
    size_t word_count() const { return seq_.size(); }
    size_t byte_count() const { return seq_.size() * 4; }
    void clear() { seq_.clear(); }

private:
    std::vector<uint32_t> seq_;
};

// ─── sequence app ───
// Wraps an instruction stream → aiebu ELF → xrt::module → kernel.
// Runs with a set of BOs whose addresses are patched via DDR_PATCH records.
class aie_seq_app {
public:
    aie_seq_app(void * device, const std::string & xclbin_path);
    ~aie_seq_app();

    // set the instruction stream (rebuilds the kernel module)
    void set_sequence(const std::vector<uint32_t> & seq);

    // run with N BOs (up to 5: bo0..bo4)
    // returns 0 on success, non-zero on error
    int run(aie_seq_bo * bos, int n_bos);

private:
    void * device_ = nullptr;    // xrt::device*
    void * module_ = nullptr;    // xrt::module*
    void * kernel_ = nullptr;    // xrt::ext::kernel*
    void * xclbin_ = nullptr;    // xrt::xclbin*
    bool valid_ = false;
    uint32_t seq_version_ = 0;
    std::string xclbin_path_;
    void * impl_ = nullptr;  // aie_seq_app_impl*
};

// aiebu C API (from /usr/lib/libaiebu.a)
extern "C" {
// aiebu_assembler_buffer_type_blob_instr_transaction = 1
uint32_t aiebu_assembler_get_elf(
    uint32_t buffer_type,
    char * code_data, size_t code_size,
    char * patch_data, size_t patch_size,
    void ** elf_buf,
    char * extra1, size_t extra1_size,
    char * extra2, char * extra3,
    void * extra4, size_t extra4_size
);
}

#endif // __GGML_AIE_SEQ_HPP__
