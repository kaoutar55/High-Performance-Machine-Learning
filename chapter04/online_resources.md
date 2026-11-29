# Chapter 4 online resources

Optimizing with torch.compile and Kernel Fusion

This document collects the hands-on exercises for Chapter 4. They expand the five exercises in Section 5 of the companion notebook [`chapter04_companion.ipynb`](chapter04_companion.ipynb). The knowledge check answers are in the chapter README, under [Knowledge check answers](README.md#knowledge-check-answers), with the version-specific notes that the print chapter refers to in [Online resources](README.md#online-resources). Section names refer to the chapter.

## Exercises

### Exercise 4.1: A tensor-valued branch without a graph break

**Goal:** Confirm that a value-dependent selection written with `torch.where` stays inside the captured graph, and that a Python branch on a tensor value breaks it, as described in *Fixing the breaks* and Table 4.1.

**What to run:** Section 1 of `chapter04/chapter04_companion.ipynb`, on a Colab T4 or any recent NVIDIA GPU. Add the two variants of `GPT2Clean` below and pass each to `torch._dynamo.explain`, calling `torch._dynamo.reset()` before each call as the notebook does.

```python
class GPT2Where(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        x = self.model.transformer.wte(input_ids)
        x = torch.where(x > 0, x, x * 0.01)   # selection inside the graph
        return self.model(inputs_embeds=x).logits

class GPT2Branch(GPT2Where):
    def forward(self, input_ids):
        x = self.model.transformer.wte(input_ids)
        if x.sum() > 0:                       # Python branch on a tensor value
            x = x * 0.5
        return self.model(inputs_embeds=x).logits
```

**Predict first:** Write down the graph count and the graph break count that `explain` will report for `GPT2Clean`, `GPT2Where` and `GPT2Branch`, using the three patterns that account for most breaks in *Diagnosing and fixing graph breaks*. Note the line that you expect the break reason of `GPT2Branch` to name.

**Measure:** Record `graph_count`, `graph_break_count` and each entry of `break_reasons` with its `user_stack` line. Run the same code once more as a script with the environment variable `TORCH_LOGS="graph_breaks"` set before Python starts, and compare the printed breaks with the `explain` output.

**Check:** `GPT2Where` should report the same counts as `GPT2Clean`, and `GPT2Branch` at least one break whose reason names the `if` line. A break in `GPT2Where` points to another operation in the edited forward: read the line in its break reason and match it to a row of Table 4.1.

### Exercise 4.2: reduce-overhead on a small forward pass

**Goal:** Measure what CUDA graphs add to the default compile mode on a small-batch forward pass, the case that *Choosing a compile mode*, *CUDA graphs and their constraints* and Principle #10 describe.

**What to run:** Section 2 of the notebook, with a third variant compiled as `torch.compile(model, mode="reduce-overhead")`. A Colab T4 or any recent NVIDIA GPU runs it. This GPT-2 forward has no static KV cache, so the crash that the chapter reports for the hand-compiled Gemma-2B forward with a static cache (Table 4.2 and the online resources in `chapter04/README.md`) does not apply. If the process crashes on your versions, record the PyTorch and transformers releases and continue with the default mode.

**Predict first:** From the eager profile, count the kernels in one forward pass and compare the total CUDA time with the wall-clock time of one call. Write down whether the forward is launch-bound on your GPU, and predict the ratio of the reduce-overhead median to the default-mode median: close to 1 when the GPU is busy for most of the call, as on the T4 in the case study, and below 1 when the gaps between kernels take a large share of the call (Figure 4.10).

**Measure:** For eager, default and reduce-overhead, run five warm-up calls (reduce-overhead records its CUDA graphs during warm-up), then time 20 consecutive forward passes with `torch.cuda.synchronize()` before and after each call, and report the median and the range. Record the kernel count and the total CUDA time from the profiler for each variant.

**Check:** Compare the measured ratios with your prediction. The profiler's CUDA time counts GPU work, which CUDA graphs leave largely unchanged, so the gain appears in wall-clock time. If reduce-overhead gives no gain on a GPU with large gaps between kernels, look in the log for a message that Inductor skipped CUDA graphs for part of the graph, and for the reason it gives, for example an input mutated in place.

### Exercise 4.3: Recompilations across sequence lengths

**Goal:** Count the compilations that five sequence lengths cause with `dynamic=False`, with the default automatic dynamic shapes and with the sequence dimension marked dynamic (*Dynamic shapes and recompilation*, Figure 4.11).

**What to run:** The notebook's setup cells, then the sketch below. Set `TORCH_LOGS="recompiles"` with `os.environ` before `torch` is imported (in Colab, restart the session and set it in the first cell), so that each recompilation prints the guard that failed.

```python
lengths = [32, 64, 128, 256, 512]

def first_calls(setting):
    torch._dynamo.reset()
    m = GPT2LMHeadModel.from_pretrained('gpt2').to(dev).eval()
    c = torch.compile(m, dynamic=False) if setting == 'static' else torch.compile(m)
    times = []
    for n in lengths:
        ids = torch.randint(0, tokenizer.vocab_size, (1, n), device=dev)
        if setting == 'marked':
            torch._dynamo.mark_dynamic(ids, 1)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            c(ids)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    return times

for s in ('static', 'default', 'marked'):
    print(s, [round(t, 2) for t in first_calls(s)])
```

**Predict first:** For each setting, write down the number of compilations and the lengths at which they occur, from the rules in *Dynamic shapes and recompilation*.

**Measure:** Record the first-call time at each length and the recompilation messages for each setting. Then call each compiled model again at all five lengths and record the median of 20 warm calls per length.

**Check:** A first call that takes seconds compiled at that call, and the number of such calls should match the recompile log and your prediction. A recompilation in the marked setting points to a guard on a value other than the sequence length, which the log names; for a dimension that the compiler specializes, the chapter gives `torch._dynamo.maybe_mark_dynamic`. Compare the warm times of the marked graph and of the specialized graphs at the same length: the chapter states that a dynamic graph is slightly slower per call.

### Exercise 4.4: A warm Inductor cache and the break-even point

**Goal:** Measure the first call with an empty and with a warm on-disk compiler cache, and turn the result into a break-even count (*Paying for warmup once*, *Production warm-up and cache management*, Figure 4.13).

**What to run:** Section 4 of the notebook with `inductor_config.fx_graph_cache = True` in place of `False`, and with `TORCHINDUCTOR_CACHE_DIR` set with `os.environ` to an empty directory under `/content` before `torch` is imported. Run the cell once, restart the session (Runtime > Restart session, which keeps the files under `/content`), set the same directory and run it again. To match the chapter's GPT-2 measurement, also run it with a 512-token input in FP32.

**Predict first:** Break-even calls = first-call cost ÷ time saved per call. From the notebook's warm compiled median and a warm eager median of the same input, write down the break-even count with the empty cache. Predict where the warm-cache first call falls between one steady-state call and the empty-cache first call, given that Dynamo still traces the model in each new process.

**Measure:** Record the empty-cache first call, the warm-cache first call in the new process, and the medians of 20 warm compiled calls and 20 eager calls. Repeat the restart and the warm-cache measurement five times and report the median, as the chapter does.

**Check:** Compare the ratio of the empty-cache to the warm-cache first call with the GPT-2 values in *Production warm-up and cache management* for the GPU closest to yours (A100, H100 or T4). If the warm-cache first call is as long as the empty-cache one, the new process did not find the cache: check that the variable was set before `torch` was imported and that the directory contains files after the first run. Repeat the break-even calculation for the regional compilation in the notebook's last cell: a smaller saving per call moves the break-even point later.

### Exercise 4.5: Compiling with fullgraph=True

**Goal:** Use `fullgraph=True` to find the first graph break in a model and trace it to its source (*Finding the breaks*, *A debugging walkthrough*, Principle #8).

**What to run:** In the notebook, compile `GPT2LMHeadModel` with `torch.compile(model, fullgraph=True)` and call it on `input_ids`, then do the same with `GPT2WithBreaks` from Section 1. As a larger case, compile the case study's embedding encoder with `fullgraph=True`, as *Compiling the embedding encoder* does, on a 16 GB GPU.

**Predict first:** From the `explain` results of Section 1, write down whether each model compiles under `fullgraph=True`, and for `GPT2WithBreaks` the line that the error will name.

**Measure:** Record the exception type, its message and the source line it names, with the PyTorch and transformers versions. For each model that raises, run `torch._dynamo.explain` and list all of its breaks.

**Check:** `fullgraph=True` stops at the first break and `explain` lists all of them, so the first break reason from `explain` should name the line in the error. If a model that you expected to compile raises, the named line is in the library's source: find it in the installed transformers modeling file, match it to a row of Table 4.1, and write down the fix that the table gives or the region that you would compile separately.
