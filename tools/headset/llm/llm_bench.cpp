// Command-line benchmark for an ONNX Runtime GenAI model on the Quest 3.
// Usage: llm_bench <model_dir> <prompt> [max_new_tokens] [threads]
// Prints the reply as it streams, then one JSON line with load time,
// time to first token, decode rate and peak resident memory.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "ort_genai.h"

using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

static long vm_hwm_kb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) return std::atol(line.c_str() + 6);
  }
  return -1;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model_dir> <prompt> [max_new_tokens] [threads]\n", argv[0]);
    return 2;
  }
  const char* model_dir = argv[1];
  const std::string user = argv[2];
  const int max_new = argc > 3 ? std::atoi(argv[3]) : 128;
  const int threads = argc > 4 ? std::atoi(argv[4]) : 0;

  try {
    auto t0 = Clock::now();
    auto config = OgaConfig::Create(model_dir);
    if (threads > 0) {
      const std::string overlay =
          "{\"model\":{\"decoder\":{\"session_options\":{\"intra_op_num_threads\":" +
          std::to_string(threads) + "}}}}";
      config->Overlay(overlay.c_str());
    }
    auto model = OgaModel::Create(*config);
    auto tokenizer = OgaTokenizer::Create(*model);
    auto stream = OgaTokenizerStream::Create(*tokenizer);
    auto t1 = Clock::now();

    // Llama 3 chat format.
    const std::string prompt =
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a concise assistant running on a VR headset.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n" +
        user +
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";

    auto sequences = OgaSequences::Create();
    tokenizer->Encode(prompt.c_str(), *sequences);
    const size_t prompt_tokens = sequences->SequenceCount(0);

    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", static_cast<double>(prompt_tokens + max_new));
    params->SetSearchOptionBool("do_sample", false);

    auto generator = OgaGenerator::Create(*model, *params);
    auto t2 = Clock::now();
    generator->AppendTokenSequences(*sequences);

    Clock::time_point t_first{};
    int generated = 0;
    while (!generator->IsDone()) {
      generator->GenerateNextToken();
      const size_t n = generator->GetSequenceCount(0);
      const int32_t tok = generator->GetSequenceData(0)[n - 1];
      if (generated == 0) t_first = Clock::now();
      ++generated;
      std::cout << stream->Decode(tok) << std::flush;
    }
    auto t3 = Clock::now();
    std::cout << "\n";

    const double load_s = seconds(t0, t1);
    const double ttft_s = seconds(t2, t_first);
    const double decode_s = seconds(t_first, t3);
    const double decode_tps = generated > 1 ? (generated - 1) / decode_s : 0.0;
    const double prefill_tps = ttft_s > 0 ? prompt_tokens / ttft_s : 0.0;
    std::printf(
        "{\"threads\":%d,\"prompt_tokens\":%zu,\"new_tokens\":%d,\"load_s\":%.3f,"
        "\"ttft_s\":%.3f,\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"peak_rss_mb\":%.1f}\n",
        threads, prompt_tokens, generated, load_s, ttft_s, prefill_tps, decode_tps,
        vm_hwm_kb() / 1024.0);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
