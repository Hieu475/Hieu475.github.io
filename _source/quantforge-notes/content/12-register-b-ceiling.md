---
title: Level with Marlin, and why it stops there: one register-B kernel, a planner that measures, and the ways my benchmarks lied
date: 2026-12-14
order: 12
summary: After replacing four decode and prefill kernels with one, QuantForge's W4A16 GEMM runs at 1.00x of Marlin (geometric mean of 130 cells on an RTX 4050). Why it does not go further, two memory bugs, and six measurement mistakes.
tags: kernels, vllm
stat: 1.00x
stat_label: of Marlin, geometric mean of 130 kernel cells, RTX 4050
---

## TL;DR {#tldr}

* **One hand-written kernel** now covers every row count, and a planner measures its configuration per layer shape.
* **Kernel level, RTX 4050 Laptop:** 1.00x of Marlin and 0.98x of Humming over 130 cells (10 layer shapes, 1 to 4096 rows). The worst cell is 0.81x.
* **In vLLM (Qwen2.5-1.5B):** 0.99x to 1.00x of Marlin at 1 and 64 requests, 0.95x to 0.96x at 128 and 256.
* **This is the ceiling** of doing the same arithmetic on the same weights.
* **Status:** these results come from the 0.8.0 development branch, which is not released yet. Nothing here was measured on the RTX 3090.

## One kernel {#kernel}

<p>The previous version had four register-B kernels for different row counts. They used 226 to 249 of the 255 registers and issued about twice Marlin's instructions. One kernel replaced them. The change that paid most afterwards was small: fetching weights four steps ahead instead of two.</p>

<p>How to split K and how many rows a block holds depend on the layer shape too much for a rule, so both are measured on the layer's own weights and cached. The last change splits only the tiles of the final, partly filled wave: 2 to 3 % at 256 to 1024 rows on shapes with few output columns, nothing on wide ones.</p>

## Where the numbers land {#numbers}

<table>
<thead><tr><th>rows</th><th>1 to 32</th><th>48 to 256</th><th>512 to 1024</th><th>2048 to 4096</th><th>all</th></tr></thead>
<tbody>
<tr><td>vs Marlin, geometric mean</td><td>1.01</td><td>1.02</td><td>0.97</td><td>0.96</td><td>1.00</td></tr>
<tr><td>worst cell</td><td>0.93</td><td>0.87</td><td>0.94</td><td>0.81</td><td>0.81</td></tr>
<tr><td>vs Humming, geometric mean</td><td>0.99</td><td>1.01</td><td>0.95</td><td>0.91</td><td>0.98</td></tr>
</tbody></table>

<p>Time of the other library divided by ours, above 1 means QuantForge is faster. Cold weights, CUDA graph replays, median of three interleaved rounds. The layer shapes are those of the Qwen2.5-1.5B and 3B-class models.</p>

<p>Tokens per second in vLLM, Qwen2.5-1.5B GPTQ, both measured in one session:</p>

<table>
<thead><tr><th>requests</th><th>1</th><th>64</th><th>128</th><th>256</th></tr></thead>
<tbody>
<tr><td>Marlin</td><td>142</td><td>5769</td><td>7103</td><td>7694</td></tr>
<tr><td>QuantForge</td><td>141</td><td>5795</td><td>6798</td><td>7319</td></tr>
</tbody></table>

## Why it stops there {#ceiling}

<p>Same weight format and same <code>mma.m16n8k16</code> instruction means the same two bills.</p>

* **Few rows: reading the weights.** At one row of 8192 x 3072 both take about 75 us, almost all of it reading weights from DRAM.
* **Many rows: the Tensor Cores.** At 1024 rows of the same shape Marlin reaches 44 to 46 TFLOP/s and QuantForge about 43. The measured peak of fp16 <code>mma.sync</code> on this GPU is 44 to 45.

<p>In between, the differences come from how work fills the SMs, not from instruction count. On one shape (8960 x 1536) a configuration running 34 % fewer instructions was slower, and I still cannot explain what limits it.</p>

## Two memory bugs {#memory}

<p><strong>The planner ate the KV cache.</strong> It flushes L2 with a 256 MiB buffer that was never freed. vLLM sizes its KV cache from the free memory after loading, so a first start had 46,432 tokens instead of 56,256. I first blamed another process, which was wrong.</p>

<p><strong>Out of memory from fragmentation.</strong> Llama-3.2-3B on 6 GB sometimes ran out of memory although its live tensors equal Marlin's (4086 against 4085 MiB). Loading left about 900 MiB reserved and unusable in 177 segments, the largest hole 126 MiB. One <code>torch.cuda.empty_cache()</code> before repacking each layer leaves 237 MiB free where there were 37 or none: 30 of 30 starts passed. Compare <code>reserved</code>, not only <code>allocated</code>.</p>

## How the measurements lied {#benchmarks}

1. **Flushing L2 by writing** leaves dirty lines whose write-back slows the next kernel. Flush by reading.
2. **The first timing after warm-up** can be 20 % slow. Whoever is always measured first always loses. Discard it, alternate the order, run an A/A check.
3. **A stale plan cache** hid an improvement: a cell read 0.79x that a fresh plan ran at 0.995x.
4. **Too few samples in the last pick.** As the GPU warmed, the planner chose 48-row blocks for one shape (0.77x instead of 0.965x). Four interleaved rounds and the median fixed it.
5. **Numbers from two sessions do not compare.** Marlin itself moved by 4 % at 256 requests.
6. **A tokens-per-second gap may be the KV cache**, not the kernel. Check the token counts and preemption first.

## What did not work {#negative}

* Entropy coding the INT4 weights: up to 13 % fewer bytes in theory, 3.6 to 4.3 times slower in practice.
* 3-bit gate and up layers: 3 to 8 % more tokens per second at 1 to 32 requests, perplexity from 12.61 to 13.85.
* A 96-row block: spills and runs 1.5 times slower.
* Trimming instructions on the long, narrow layer: fewer instructions, not faster.

## What would be different? {#different}

<p>I wanted something that sets this apart from Marlin and checked three ideas before building them. vLLM's Humming already generates kernels just in time for many formats. Hadamard rotation for W4A8 is supported across Humming, vLLM and llm-compressor (read from the installed code, not run side by side). That rotation can hurt at the down projection with massive activations is published (SignRot, arXiv 2611.16502). So this project's value is the complete path from compiler to serving and what measuring it taught, not a speed record.</p>
