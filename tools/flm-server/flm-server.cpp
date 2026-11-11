// llama-mimo — llama.cpp fork tool serving MiMo-V2.6-Distill-Qwen-9B on the
// AMD XDNA2 NPU (Ryzen AI 300) through FastFlowLM's MIT-licensed engine,
// in-process, behind an OpenAI-compatible HTTP API.
//
// Design: llama.cpp owns the HTTP/API layer; the NPU engine owns the graph.
// One binary, one build — `llama-mimo --npu-slot Qwen3.5-9B-NPU2`.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <mutex>
#include <cstring>
#include <csignal>

#include "runner.hpp"
#include "server/streaming_ostream_openai.hpp"
#include "model_list.hpp"
#include "program_args.hpp"

namespace {

std::mutex g_engine_mtx;   // FLM engine is single-session

// ---- std::ostream sink that emits OpenAI SSE chunks -------------------------
class sse_streambuf : public std::streambuf {
public:
    sse_streambuf(httplib::DataSink& sink, const std::string& model)
        : sink_(sink), model_(model) {}
    bool ok() const { return !closed_; }
    void send_done() {
        if (!closed_) { sink_.write("data: [DONE]\n\n", 14); closed_ = true; }
    }
protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof()) return traits_type::eof();
        buf_.push_back(char(ch));
        return ch;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        buf_.append(s, size_t(n));
        flush_frame();
        return n;
    }
    int sync() override { flush_frame(); return 0; }
private:
    void flush_frame() {
        if (closed_ || buf_.empty()) return;
        json chunk = {
            {"id", "chatcmpl-llamamimo"}, {"object", "chat.completion.chunk"},
            {"created", time(nullptr)}, {"model", model_},
            {"choices", json::array({ {
                {"index", 0},
                {"delta", {{"content", buf_}}},
                {"finish_reason", nullptr} } })}};
        std::string frame = "data: " + chunk.dump() + "\n\n";
        if (!sink_.write(frame.data(), frame.size())) { closed_ = true; }
        buf_.clear();
    }
    httplib::DataSink& sink_;
    std::string model_, buf_;
    bool closed_ = false;
};

// Read the model's chat_template.jinja is overkill for v1: MiMo/Qwen use
// ChatML. Build the prompt with im_start/im_end and a thinking toggle.
std::string render_chatml(const json& messages, bool enable_thinking) {
    std::string out;
    for (const auto& m : messages) {
        std::string role = m.value("role", "user");
        std::string content = m.value("content", "");
        if (role == "system") {
            out += "<|im_start|>system\n" + content + "<|im_end|>\n";
        } else if (role == "assistant") {
            out += "<|im_start|>assistant\n" + content + "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
    }
    out += "<|im_start|>assistant\n";
    if (!enable_thinking) out += "<think>\n\n</think>\n\n";
    return out;   // thinking ON: model emits <think>...</think>; OpenWebUI renders it
}

} // namespace

int main(int argc, char** argv) {
    std::string slot = "qwen3.5:9b";   // FLM family tag
    std::string host = "127.0.0.1";
    int port = 8080;
    int ctx_len = -1;          // -1 = FLM model default (32768)
    bool enable_thinking = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--npu-slot") slot = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--ctx-len") ctx_len = std::stoi(next());
        else if (a == "--thinking") enable_thinking = next() != "false";
        else if (a == "--help" || a == "-h") {
            std::cout << "usage: llama-mimo [--npu-slot NAME] [--host H] [--port P]"
                         " [--ctx-len N] [--thinking true|false]\n"
                         "  serves the FastFlowLM NPU slot via an OpenAI-compatible API\n";
            return 0;
        }
    }

    std::string models_dir = std::string(getenv("HOME") ? getenv("HOME") : ".")
                             + "/.config/flm/models";


    // ---- engine init (FLM Runner owns device + auto_model + tokenizer) ----
    program_args_t args;         // defaults; Runner reads what it needs
    args.model_tag = slot;
    args.ctx_length = ctx_len;   // -1 = model default
    args.host = host;
    args.port = port;
    args.command = "serve";
    args.sub_process_mode = false;

    std::string list_path = "/usr/share/flm/model_list.json";
    if (!std::filesystem::exists(list_path))
        list_path = "flm/src/model_list.json";   // vendored copy
    // model_list derives on-disk model dirs from exe_dir: point it at the
    // user's flm config dir so slots resolve under ~/.config/flm/models
    std::string exe_dir = models_dir.substr(0, models_dir.find_last_of('/'));
    static model_list supported_models(list_path, exe_dir);
    static ModelDownloader downloader(supported_models);
    static Runner runner(supported_models, downloader, args);

    httplib::Server svr;

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json out = {{"object", "list"}, {"data", json::array({
            {{"id", "mimo"}, {"object", "model"}, {"owned_by", "llama-mimo-npu"}}})}};
        res.set_content(out.dump(), "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(json({{"status", "ok"}, {"tag", slot}}).dump(),
                        "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req,
                                         httplib::Response& res) {
        json body;
        try { body = json::parse(req.body); }
        catch (...) { res.status = 400; res.set_content("{\"error\":\"bad json\"}", "application/json"); return; }

        bool stream = body.value("stream", false);
        bool think = body.value("chat_template_kwargs",
                                json::object()).value("enable_thinking", enable_thinking);
        std::string prompt = render_chatml(body.value("messages", json::array()), think);
        int max_tokens = body.value("max_tokens", body.value("max_completion_tokens", 512));
        float temperature = body.value("temperature", 0.6f);
        float top_p = body.value("top_p", 0.95f);
        int top_k = body.value("top_k", 20);

        std::lock_guard<std::mutex> lock(g_engine_mtx);

        chat_meta_info_t meta;
        lm_uniform_input_t input;
        input.prompt = prompt;
        if (body.contains("tools") && !body["tools"].is_null())
            input.tools = body["tools"];              // OpenAI tools passthrough
        runner.engine()->clear_context();   // stateless per request
        fprintf(stderr, "[llama-mimo] insert: images=%zu audios=%zu messages=%d prompt_len=%zu first40=%.40s\n",
                input.images.size(), input.audios.size(),
                input.messages.is_null() ? -1 : (int)input.messages.size(),
                input.prompt.size(), input.prompt.c_str());

        auto set_stream_params = [&]() {
            runner.engine()->set_temperature(temperature);
            runner.engine()->set_topp(top_p);
            runner.engine()->set_topk(top_k);
        };

        if (stream) {
            res.set_header("X-Engine", "npu-flm-inprocess");
            res.set_chunked_content_provider(
                "text/event-stream",
                [&, done = false, meta, input, max_tokens, temperature, top_p, top_k]
                (size_t, httplib::DataSink& sink) mutable {
                    if (done) return false;
                    done = true;
                    // The provider runs after the handler has returned, so all
                    // per-request state above is captured BY VALUE; capturing
                    // by reference dangles and corrupts the input (the
                    // load_image SEGV we chased for hours).
                    // Sampler params must be applied after insert() — the
                    // engine is not ready for them before prefill.
                    std::ostringstream oss_null;
                    if (!runner.engine()->insert(meta, input)) return false;
                    runner.engine()->set_temperature(temperature);
                    runner.engine()->set_topp(top_p);
                    runner.engine()->set_topk(top_k);
                    std::string text = runner.engine()->generate(meta, max_tokens, oss_null);
                    auto emit = [&](const json& j) {
                        std::string f = "data: " + j.dump() + "\n\n";
                        sink.write(f.data(), f.size());
                    };
                    emit({{"id", "chatcmpl-llamamimo"}, {"object", "chat.completion.chunk"},
                          {"created", time(nullptr)}, {"model", "mimo"},
                          {"choices", json::array({ {{"index", 0},
                           {"delta", {{"role", "assistant"}, {"content", text}}},
                           {"finish_reason", nullptr}} })}});
                    emit({{"id", "chatcmpl-llamamimo"}, {"object", "chat.completion.chunk"},
                          {"created", time(nullptr)}, {"model", "mimo"},
                          {"choices", json::array({ {{"index", 0},
                           {"delta", json::object()},
                           {"finish_reason",
                            meta.stop_reason == MAX_LENGTH_REACHED ? "length" : "stop"}} })}});
                    sink.write("data: [DONE]\n\n", 16);
                    return false;
                });
        } else {
            std::ostringstream os;
            if (!runner.engine()->insert(meta, input)) {
                res.status = 500;
                res.set_content("{\"error\":\"prefill failed\"}", "application/json");
                return;
            }
            set_stream_params();
            std::string text = runner.engine()->generate(meta, max_tokens, os);
            json out = {
                {"id", "chatcmpl-llamamimo"}, {"object", "chat.completion"},
                {"created", time(nullptr)}, {"model", "mimo"},
                {"choices", json::array({ {
                    {"index", 0},
                    {"message", {{"role", "assistant"}, {"content", text}}},
                    {"finish_reason",
                     meta.stop_reason == MAX_LENGTH_REACHED ? "length" : "stop"} } })},
                {"usage", {{"prompt_tokens", meta.prompt_tokens},
                           {"completion_tokens", meta.generated_tokens},
                           {"total_tokens", meta.prompt_tokens + meta.generated_tokens}}},
                {"timings", {{"prefill_tps",
                              meta.prefill_duration > 0 && meta.prefill_duration < 3.6e12
                                  ? meta.prompt_tokens / (meta.prefill_duration / 1e9) : 0.0},
                             {"decode_tps",
                              meta.decoding_duration > 0 && meta.decoding_duration < 3.6e12
                                  ? meta.generated_tokens / (meta.decoding_duration / 1e9) : 0.0},
                             {"ttft_s",
                              meta.prefill_duration > 0 && meta.prefill_duration < 3.6e12
                                  ? meta.prefill_duration / 1e9 : 0.0}}}};
            res.set_header("X-Engine", "npu-flm-inprocess");
            res.set_content(out.dump(), "application/json");
        }
    });

    std::signal(SIGPIPE, SIG_IGN);
    std::cout << "[llama-mimo] tag=" << slot << " http://" << host << ":" << port
              << " (OpenAI-compatible)\n";
    if (!svr.listen(host, port)) {
        std::cerr << "[llama-mimo] failed to bind " << host << ":" << port << "\n";
        return 1;
    }
    return 0;
}
