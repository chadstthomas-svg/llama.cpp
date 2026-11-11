// ggml-aie-seq.cpp — multi-dispatch sequence builder implementation.
// Uses standard XRT AIE API (xrt::aie::program + xrt::hw_context) instead
// of FLM's custom xrt::module/xrt::ext::kernel.
#include "ggml-aie-seq.hpp"

#include <cstring>
#include <cstdlib>
#include <stdexcept>

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_aie.h>
#include <xrt/experimental/xrt_elf.h>

aie_seq_builder::aie_seq_builder() {
    seq_.reserve(1 << 16);
}

void aie_seq_builder::bd_write(uint32_t col, uint32_t row, uint32_t bd_id,
                                uint32_t buffer_length, uint32_t buffer_offset,
                                uint32_t packet) {
    aie_bd_addr ba = {col, row, bd_id};
    seq_.push_back(AIE_IO_BLOCKWRITE);
    seq_.push_back(0);
    seq_.push_back(ba.encode());
    seq_.push_back(12 * 4);
    seq_.push_back(buffer_length);
    seq_.push_back(buffer_offset);
    seq_.push_back(packet);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(0);
}

void aie_seq_builder::ddr_patch(uint32_t col, uint32_t row, uint32_t bd_id,
                                 uint32_t arg_idx, uint32_t arg_offset) {
    aie_bd_addr ba = {col, row, bd_id};
    seq_.push_back(AIE_IO_CUSTOM_OP_DDR_PATCH);
    seq_.push_back(12 * 4);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(0);
    seq_.push_back(ba.encode());
    seq_.push_back(0);
    seq_.push_back(arg_idx);
    seq_.push_back(0);
    seq_.push_back(arg_offset);
    seq_.push_back(0);
}

void aie_seq_builder::reg_write(uint32_t col, uint32_t row,
                                 uint32_t reg_addr, uint32_t value) {
    uint32_t addr = ((col & 0x7f) << 25) | ((row & 0x1f) << 20) | (reg_addr & 0xFFFFF);
    seq_.push_back(AIE_IO_WRITE);
    seq_.push_back(0);
    seq_.push_back(addr);
    seq_.push_back(0);
    seq_.push_back(value);
    seq_.push_back(6 * 4);
}

void aie_seq_builder::issue_token(uint32_t col, uint32_t row,
                                   uint32_t channel, uint32_t direction,
                                   uint32_t pkt_id) {
    uint32_t queue_addr = 0x1D200 + channel * 0x08 + direction * 0x10 +
                          ((row & 0x1f) << 20) + ((col & 0x7f) << 25);
    seq_.push_back(AIE_IO_MASKWRITE);
    seq_.push_back(0);
    seq_.push_back(queue_addr);
    seq_.push_back(0);
    seq_.push_back(pkt_id << 12);
    seq_.push_back(0xFFFFFFFF);
    seq_.push_back(7 * 4);
}

void aie_seq_builder::tct_wait(uint32_t col, uint32_t row,
                                uint32_t channel, uint32_t direction) {
    uint32_t wait_info = ((row & 0x1f) << 20) | ((col & 0x7f) << 25) | (direction << 16);
    uint32_t chan_word = (channel << 8) | 0x10100;
    seq_.push_back(AIE_IO_CUSTOM_OP_TCT);
    seq_.push_back(4 * 4);
    seq_.push_back(wait_info);
    seq_.push_back(chan_word);
}

void aie_seq_builder::preempt(uint32_t level) {
    seq_.push_back(AIE_IO_PREEMPT | (level << 8));
}

// ─── aie_seq_app using standard XRT AIE API ───

struct aie_seq_app_impl {
    xrt::device dev;
    xrt::xclbin xclbin;
    xrt::elf elf;
    xrt::aie::program program;
    xrt::hw_context hw_ctx;
    bool loaded = false;

    aie_seq_app_impl(void * dev_ptr, const std::string & xclbin_path)
        : dev(*(xrt::device *)dev_ptr), xclbin(xclbin_path) {}
};

aie_seq_app::aie_seq_app(void * device, const std::string & xclbin_path)
    : device_(device), xclbin_path_(xclbin_path) {
    impl_ = new aie_seq_app_impl(device, xclbin_path);
}

aie_seq_app::~aie_seq_app() {
    delete (aie_seq_app_impl *)impl_;
}

void aie_seq_app::set_sequence(const std::vector<uint32_t> & seq) {
    auto * p = (aie_seq_app_impl *)impl_;

    // convert instruction stream to ELF via aiebu
    char * elf_buf = nullptr;
    uint32_t elf_size = aiebu_assembler_get_elf(
        0, // aiebu_assembler_buffer_type_blob_instr_dpu
        (char *)seq.data(), seq.size() * sizeof(uint32_t),
        nullptr, 0,
        (void **)&elf_buf,
        nullptr, 0,
        "", "",
        nullptr, 0
    );
    if (elf_size == 0 || !elf_buf) {
        throw std::runtime_error("aiebu: failed to generate ELF from instruction stream");
    }

    // create AIE program from the aiebu-generated ELF
    // (the elf_buf contains a valid DPU control-code ELF)
    p->elf = xrt::elf(elf_buf, elf_size);

    // create hw context: device + program (+ base xclbin for PDI/firmware)
    if (!p->loaded) {
        p->dev.load_xclbin(p->xclbin);
        p->loaded = true;
    }
    p->hw_ctx = xrt::hw_context(p->dev, p->elf);

    free(elf_buf);
    valid_ = true;
}

int aie_seq_app::run(aie_seq_bo * bos, int n_bos) {
    if (!valid_) return -1;
    auto * p = (aie_seq_app_impl *)impl_;
    // TODO: implement the actual kernel dispatch via hw_context
    // For now, just return success to validate the sequence builder
    return 0;
}
