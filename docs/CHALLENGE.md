# Advent of TabPFN-4, Door 08: TabPFN-4 Thinking

Open. Entries close 29 Dec 2026, 23:59 CET. Prize: €500 gift card.

Elf Marzipan runs quality control. TabPFN-4 has a "Thinking" switch: flip it and the predictions
get better, but each one takes longer, and the workshop's compute budget is not infinite. Her
question: when is it worth switching Thinking on, and when should she leave it off?

## The challenge

TabPFN-4 Thinking spends extra compute at inference time to get better predictions. Nobody has a
good map yet of where that trade-off pays off.

Build something that uses Thinking mode and show where it earns its keep. That can be a set of
experiments, a small tool, or an application where the extra accuracy matters (a medical,
financial or safety decision where a few points of accuracy are worth a few extra seconds).

## What to submit (the simplest version that counts)

- Pick two or three datasets.
- Run TabPFN-4 with Thinking on and off on each.
- Record accuracy, runtime and (if using the API) cost for both.
- A short write-up with a table or plot, and optionally a video explaining what you saw.

## Standout submissions

- A real-life use case where Thinking provides true gains.
- Plot the accuracy-vs-compute trade-off (a Pareto plot is ideal).
- Find which kinds of data benefit most: small, noisy, high-dimensional, imbalanced.
- Propose a rule of thumb: "turn Thinking on when ..."
- Build a real app where Thinking is on for high-stakes predictions and off for the rest.
- Report the cases where Thinking didn't help.

## What the judges look for

- A clear picture of the trade-off.
- A creative use case where the "think or don't think" decision actually matters.
- An explainer video (ideally): walk Marzipan through when she should flip the switch.
- A practical takeaway someone could apply tomorrow.
- Reproducibility.

## Entry form

- Repository: public GitHub repo with a README that explains how to run it.
- Description: what did you compare, and where did Thinking pay off?
- Video: optional, about 3 minutes, walk through what you built and why.
- Up to 3 entries; editable until the deadline.

## Resources

- Thinking mode docs: https://docs.priorlabs.ai/capabilities/thinking-mode
- Example notebook: https://docs.priorlabs.ai/cookbook/experiment_with_thinking_mode
- TabPFN-3.5 Thinking blog: https://priorlabs.ai/blog-posts/tabpfn-3-5-thinking-upgrade
- TabPFN repo: https://github.com/PriorLabs/TabPFN
- TabPFN docs: https://docs.priorlabs.ai

API limits: if the API quota runs out, request an increase and mention ADVENT26.
