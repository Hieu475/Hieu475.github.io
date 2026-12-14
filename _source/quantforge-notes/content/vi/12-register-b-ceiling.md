---
title: Ngang Marlin, và vì sao dừng ở đó: một kernel register-B, một planner biết đo, và những lần benchmark đánh lừa tôi
date: 2026-12-14
order: 12
summary: Sau khi gộp bốn kernel decode và prefill thành một, GEMM W4A16 của QuantForge đạt 1,00x so với Marlin (geomean 130 ô trên RTX 4050). Vì sao không đi xa hơn, hai lỗi bộ nhớ, và sáu lỗi đo đạc.
tags: kernels, vllm
stat: 1,00x
stat_label: so với Marlin, geomean 130 ô kernel, RTX 4050
---

## TL;DR {#tldr}

* **Một kernel viết tay** phục vụ mọi số hàng, và planner đo cấu hình của nó theo từng shape.
* **Mức kernel, RTX 4050 Laptop:** 1,00x so với Marlin và 0,98x so với Humming trên 130 ô (10 layer shape, 1 đến 4096 hàng). Ô yếu nhất 0,81x.
* **Trong vLLM (Qwen2.5-1.5B):** 0,99x đến 1,00x so với Marlin ở 1 và 64 request, 0,95x đến 0,96x ở 128 và 256.
* **Đây là trần** khi làm cùng một phép tính trên cùng trọng số.
* **Trạng thái:** kết quả lấy từ nhánh phát triển 0.8.0, chưa phát hành. Chưa đo gì trên RTX 3090.

## Một kernel {#kernel}

<p>Bản trước có bốn kernel register-B cho các số hàng khác nhau. Chúng dùng 226 đến 249 trong 255 thanh ghi và phát khoảng gấp đôi số lệnh của Marlin. Một kernel đã thay cả bốn. Thay đổi có lợi nhất sau đó rất nhỏ: nạp trước weight bốn bước thay vì hai.</p>

<p>Cách chia K và số hàng của một block phụ thuộc shape quá nhiều để đặt thành quy tắc, nên cả hai được đo trên chính trọng số của layer rồi cache. Thay đổi mới nhất chỉ tách những tile của wave cuối, chưa đầy: được 2 đến 3 % ở 256 đến 1024 hàng trên shape ít cột output, không được gì trên shape rộng.</p>

## Con số {#numbers}

<table>
<thead><tr><th>số hàng</th><th>1 đến 32</th><th>48 đến 256</th><th>512 đến 1024</th><th>2048 đến 4096</th><th>tất cả</th></tr></thead>
<tbody>
<tr><td>so Marlin, geomean</td><td>1,01</td><td>1,02</td><td>0,97</td><td>0,96</td><td>1,00</td></tr>
<tr><td>ô yếu nhất</td><td>0,93</td><td>0,87</td><td>0,94</td><td>0,81</td><td>0,81</td></tr>
<tr><td>so Humming, geomean</td><td>0,99</td><td>1,01</td><td>0,95</td><td>0,91</td><td>0,98</td></tr>
</tbody></table>

<p>Thời gian của thư viện kia chia cho thời gian của QuantForge, trên 1 nghĩa là QuantForge nhanh hơn. Weight lạnh, chạy lại CUDA graph, trung vị của ba vòng xen kẽ. Các layer shape là của Qwen2.5-1.5B và các model cỡ 3B.</p>

<p>Token/giây trong vLLM, Qwen2.5-1.5B GPTQ, hai bên đo cùng một phiên:</p>

<table>
<thead><tr><th>request</th><th>1</th><th>64</th><th>128</th><th>256</th></tr></thead>
<tbody>
<tr><td>Marlin</td><td>142</td><td>5769</td><td>7103</td><td>7694</td></tr>
<tr><td>QuantForge</td><td>141</td><td>5795</td><td>6798</td><td>7319</td></tr>
</tbody></table>

## Vì sao dừng ở đó {#ceiling}

<p>Cùng định dạng weight và cùng lệnh <code>mma.m16n8k16</code> thì phải trả cùng hai chi phí.</p>

* **Ít hàng: đọc weight.** Ở một hàng của 8192 x 3072, cả hai mất khoảng 75 us, gần như toàn bộ là đọc weight từ DRAM.
* **Nhiều hàng: Tensor Core.** Ở 1024 hàng của cùng shape, Marlin đạt 44 đến 46 TFLOP/s và QuantForge khoảng 43. Đỉnh <code>mma.sync</code> fp16 đo được trên GPU này là 44 đến 45.

<p>Ở khoảng giữa, chênh lệch đến từ cách công việc lấp đầy các SM, không phải từ số lệnh. Trên một shape (8960 x 1536), cấu hình chạy ít hơn 34 % số lệnh lại chậm hơn, và tôi vẫn chưa giải thích được cái gì giới hạn nó.</p>

## Hai lỗi bộ nhớ {#memory}

<p><strong>Planner ăn mất KV cache.</strong> Nó flush L2 bằng một buffer 256 MiB không bao giờ được giải phóng. vLLM tính KV cache từ bộ nhớ còn trống sau khi nạp, nên lần khởi động đầu chỉ có 46.432 token thay vì 56.256. Lúc đầu tôi đổ cho một tiến trình khác, và đã sai.</p>

<p><strong>OOM do phân mảnh.</strong> Llama-3.2-3B trên 6 GB thỉnh thoảng hết bộ nhớ dù tensor sống bằng Marlin (4086 so với 4085 MiB). Quá trình nạp để lại khoảng 900 MiB reserved mà không dùng được trong 177 segment, lỗ lớn nhất 126 MiB. Một lệnh <code>torch.cuda.empty_cache()</code> trước khi repack mỗi layer để lại 237 MiB trống, thay vì 37 hoặc không còn gì: 30 trên 30 lượt khởi động đều qua. Hãy so <code>reserved</code>, đừng chỉ so <code>allocated</code>.</p>

## Phép đo đã đánh lừa thế nào {#benchmarks}

1. **Flush L2 bằng cách ghi** để lại dirty line, việc ghi lại làm kernel sau chậm đi. Hãy flush bằng cách đọc.
2. **Lần đo đầu sau warm-up** có thể chậm 20 %. Bên nào luôn được đo trước thì luôn thua. Bỏ lần đó, xen kẽ thứ tự, chạy A/A.
3. **Cache plan cũ** che mất một cải thiện: một ô ghi 0,79x trong khi plan mới chạy 0,995x.
4. **Vòng chọn cuối quá ít mẫu.** Khi GPU nóng dần, planner chọn block 48 hàng cho một shape (0,77x thay vì 0,965x). Bốn vòng xen kẽ và lấy trung vị đã sửa được.
5. **Số của hai phiên đo không so được.** Riêng Marlin đã lệch 4 % ở 256 request.
6. **Chênh lệch token/giây có thể do KV cache**, không phải do kernel. Kiểm số token và preemption trước.

## Những gì không hiệu quả {#negative}

* Entropy coding cho weight INT4: lý thuyết bớt được tới 13 % byte, thực tế chậm hơn 3,6 đến 4,3 lần.
* 3-bit cho layer gate và up: thêm 3 đến 8 % token/giây ở 1 đến 32 request, perplexity từ 12,61 lên 13,85.
* Block 96 hàng: bị spill và chậm hơn 1,5 lần.
* Bớt lệnh ở layer dài và hẹp: ít lệnh hơn nhưng không nhanh hơn.

## Vậy khác biệt ở đâu? {#different}

<p>Tôi muốn có thứ gì đó tách dự án này khỏi Marlin, và đã kiểm ba ý tưởng trước khi làm. Humming của vLLM đã sinh kernel just-in-time cho nhiều định dạng. Hadamard rotation cho W4A8 đã được Humming, vLLM và llm-compressor hỗ trợ (tôi đọc từ code đã cài, chưa chạy so trực tiếp). Việc rotation có thể gây hại ở down projection khi có massive activation cũng đã được công bố (SignRot, arXiv 2611.16502). Vì vậy giá trị của dự án nằm ở một đường đi hoàn chỉnh từ compiler đến serving và những gì việc đo đạc dạy được, không phải một kỷ lục tốc độ.</p>
