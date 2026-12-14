---
title: Giữ weight trong thanh ghi: decode ngang Marlin ở 1 đến 8 request, và một lỗi chỉ xuất hiện bên trong vLLM
date: 2026-12-07
order: 11
summary: Một kernel decode viết tay dequantise thẳng vào toán hạng tensor core, số đo trên RTX 4050 và RTX 3090, token rác do một buffer được cấp phát đúng lúc capture CUDA graph, và cái giá phải trả bằng bộ nhớ.
tags: vllm, kernels
stat: 1,0x
stat_label: so với Marlin ở 1 đến 8 request, RTX 3090
---

## TL;DR {#tldr}

* **Kernel decode viết tay** dequantise thẳng vào toán hạng của Tensor Core.
* **RTX 3090, Qwen2.5-7B:** ngang Marlin ở 1 đến 8 request, 0,88x ở 64.
* **Lỗi chỉ lộ ra trong vLLM:** buffer cấp phát lúc capture CUDA graph làm sinh token rác.
* **Cái giá:** thêm một bản sao weight, lấy từ KV cache.

## Ý tưởng {#idea}

<p>Các kernel decode do compiler sinh đưa tile weight đã dequantise qua shared memory và một barrier. Ở một vài hàng, công việc chủ yếu là đọc weight, nên kernel này được viết tay bằng CUDA: weight được xếp lại một lần khi nạp theo đúng thứ tự mảnh của <code>mma.m16n8k16</code>, mỗi thread đọc 16 byte và dequantise thẳng vào toán hạng nhân ma trận. Hai toán hạng được đổi chỗ (tính chuyển vị), nên tới 8 hàng lấp vừa khít một lệnh. Kernel thứ hai lo 9 đến 64 hàng bằng cách chia K cho bốn warp trong một block; số lát K tốt nhất khác nhau nhiều giữa các GPU (2 đến 3 block mỗi SM trên 3090, tới 13 trên 4050) nên giờ được đo cho từng shape layer lúc nạp weight.</p>

<p>Khác với phần còn lại của QuantForge, các kernel này không do compiler MLIR sinh ra.</p>

```mermaid
%% Kernel nào đọc bản weight nào
flowchart TD
    W["Weight INT4, layout thường"] -->|"xếp lại một lần, lúc load"| R["Bản thứ hai, theo thứ tự mảnh của mma"]
    A{"số hàng?"}
    A -->|"1–8"| K1["register-B: một lệnh mma, weight vào thẳng register"]
    A -->|"9–64"| K2["register-B: chia K cho 4 warp"]
    A -->|"65+"| K3["kernel W4A16 do compiler sinh"]
    R --> K1
    R --> K2
    W --> K3
```

## Kết quả trong vLLM {#results}

<p>Token sinh ra mỗi giây, Qwen2.5-7B GPTQ trên một RTX 3090, ba vòng. Số Marlin ở 16 đến 64 request lấy từ một lần chạy trước của cùng script trên cùng máy.</p>

<table>
<thead><tr><th>số request</th><th>1</th><th>4</th><th>8</th><th>16</th><th>32</th><th>64</th></tr></thead>
<tbody>
<tr><td>register-B (mặc định)</td><td>155</td><td>589</td><td>1131</td><td>1971</td><td>2623</td><td>3049</td></tr>
<tr><td>register-B tắt</td><td>122</td><td>472</td><td>930</td><td>1760</td><td>2522</td><td>3025</td></tr>
<tr><td>Marlin</td><td>153</td><td>588</td><td>1146</td><td>2096</td><td>2995</td><td>3478</td></tr>
</tbody></table>

<p>Qwen2.5-1.5B GPTQ trên laptop RTX 4050, hai vòng:</p>

<table>
<thead><tr><th>số request</th><th>1</th><th>4</th><th>8</th><th>16</th><th>32</th><th>64</th></tr></thead>
<tbody>
<tr><td>register-B (mặc định)</td><td>143</td><td>551</td><td>1065</td><td>2060</td><td>3592</td><td>5167</td></tr>
<tr><td>register-B tắt</td><td>132</td><td>514</td><td>1009</td><td>1962</td><td>3421</td><td>4976</td></tr>
<tr><td>Marlin</td><td>142</td><td>553</td><td>1082</td><td>2091</td><td>3675</td><td>5841</td></tr>
</tbody></table>

<p>Lợi lớn ở nơi decode bị giới hạn bởi việc đọc weight, và gần như hết ở 64 request, nơi Marlin vẫn nhanh hơn (0,88x). Token greedy trên 18 prompt của model 7B giống hệt kernel cũ và Marlin; với model 1.5B trùng 16/18, các prompt còn lại tách ra giữa hai token có xác suất gần bằng nhau.</p>

## Một phép đo từng làm kết quả đẹp hơn thực tế {#benchmark-trap}

<p>Một ghi chép trước của tôi nói prototype đã ngang Marlin ở 64 hàng. Bộ đo Marlin xả L2 bằng cách <em>ghi</em> một buffer lớn, để lại các dòng bẩn bị đẩy ra ngay trong lúc đo kernel, làm thời gian của Marlin cao hơn thực tế khoảng 1,4 lần. Xả bằng cách <em>đọc</em>, và dùng cùng một bộ đo cho mọi bên, thì sự ngang bằng biến mất. Quy tắc từ đó: một bộ đo cho tất cả.</p>

## Token rác mà không unit test nào thấy {#capture-bug}

<p>Khi bật đường split-K, vLLM sinh ra chuỗi dấu gạch chéo ngược trong khi mọi unit test đều qua. Bộ đếm của bước gộp split-K được cấp phát ở lần dùng đầu tiên. Khi lần đó rơi vào lúc capture CUDA graph, buffer lấy từ memory pool của graph và lệnh xóa về 0 chỉ được ghi vào đúng graph đó. vLLM capture một graph cho mỗi batch size, nên các graph khác đọc phải dữ liệu cũ trong pool. Cách sửa: cấp phát và xóa sẵn buffer lúc xếp lại weight, ngoài mọi lần capture. Số throughput không bị ảnh hưởng (benchmark sinh số token cố định), và cũng vì thế nó không thể lộ lỗi; giờ sau mỗi lần sửa các kernel này đều so token greedy.</p>

## Cái giá: một bản sao weight thứ hai {#price}

<p>Weight xếp lại là một bản sao thứ hai, giới hạn ở 20 phần trăm bộ nhớ GPU, và vLLM lấy phần đó từ KV cache: model 7B ở <code>gpu_memory_utilization=0.55</code> còn 63,7k token thay vì 123,4k. Register-B decode đang bật mặc định (<code>QUANTFORGE_BIR=0</code> để tắt), nên đây là đánh đổi cần biết.</p>

<p>Lối ra là một kernel prefill đọc được layout đã xếp lại, để chỉ giữ một bản. Kernel đã có và qua test; trên 4050 nó đạt 0,82 đến 1,19 tốc độ của kernel W4A16 do compiler sinh (phần lớn 0,9 đến 1,0) và 0,55 đến 0,88 của Marlin. Nó đang tắt mặc định (<code>QUANTFORGE_BIR_ONE_COPY=1</code>) trong khi được đo bên trong vLLM.</p>
