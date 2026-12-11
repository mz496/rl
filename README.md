# Reinforcement learning

> [!IMPORTANT]
> Part of a series on contributing to AI safety and understandability by building intuition in order to ask and answer better questions
>
> 1. [[repo]](https://github.com/mz496/mnist) Preliminaries (LeNet; neural nets; workflow)
> 2. [[repo]](https://github.com/mz496/gpt) Transformers (attention; tokenization; finetuning)
> 3. [here] Reinforcement learning (classical; RLHF; RLVR)

What this is: Another opinionated simple guide to spinning up in deep RL.

## Inspirations

### Why?

I created this guide in an era where reinforcement learning from human feedback and verifiable rewards (RLHF, RLVR) have been really successful in making language models work well for math and coding tasks. I've seen the same algorithms pop up over and over: DPO, PPO, GRPO, GSPO, and want to understand how they work. I'm also trying to be productive in those fields relatively soon, and so I want a straight-shot path to doing that from an undergraduate computer science and math background. This is probably not going to age super well either, since every resource is a reaction to what is most useful at the time, but for now, this is the "tight script" I wish I had while spinning up :)

### Resources
- [https://github.com/andyljones/reinforcement-learning-discord-wiki/wiki#debugging-advice](Reinforcement learning resources list): A good primer to all of the below.
- [Sutton and Barto, *Reinforcement Learning, An Introduction*, 2nd ed. (2015)](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf). Have not read in depth yet past ch 2; impressions so far:
    - Pros
        - Strong mathematical foundation, good notation in here and where I took the tabular structure inspiration.
    - Cons
        - Quite dense, not code-focused, doesn't hit modern techniques
- Morales, *Grokking Reinforcement Learning* (2020). Have not read in depth yet, but my impression is:
    - Pros
        - Great diagrams, prose, and explanations, especially with MDPs
    - Cons
        - Doesn't hit modern techniques
- [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/index.html) from OpenAI
    - Pros
        - Math is good
    - Cons
        - Slightly dated. Algos presented as just plain Python code, no progression to PyTorch etc. No DPO, GRPO.
- [RLHF book](https://rlhfbook.com)
    - Pros
        - Modern code samples such as these [policy gradient loss implementations](https://github.com/natolambert/rlhf-book/blob/16032332a01bf2eaf9d5cee61ba1344cae68f8cc/code/policy_gradients/loss.py)
    - Cons
        - Math in the textbook occasionally appears unmotivated/notation a bit unclear
- [Stanford CS224R W26 Lectures 1-4](https://cs224r.stanford.edu/)
    - Pros
        - Good diagrams, examples, and labeling with color especially
    - Cons
        - No code
- [UC Berkeley CS185/285 S26](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/)
    - Pros
        - A few good diagrams, good math in slides, and cited as inspiration for some of the Stanford slides
    - Cons
        - Code in TensorFlow
- [ARENA Chapter 2](https://learn.arena.education/chapter2_rl/22_vpg)
    - Pros
        - Guided progression
    - Cons
        - Guided progression is too straight-shotty: a lot of "here is your next step, now implement this well-scoped task" but not motivated strongly enough. Likely to result in complete implementations that a student doesn't actually understand
- Lilian Weng post: only skimmed, looks very mathy.

### Other
- [Interactive KL divergence visualization](https://robotchinwag.com/posts/kl-divergence-visualisation/)

## Lab notebook

Currently working on a learning path to simply, deeply understanding and implementing a few common RL algorithms REINFORCE, PPO, GRPO, DPO.

Principles:
- Start from first principles. If there is a generalization, introduce it as early as possible. (e.g. Schulman 2015).
- Change one thing at once. Crawl-walk-run.
- Consistent, standard notation that matches papers in the wild. Claude would sometimes reuse variables or use different notation.

Current outline (🔴 = not started, 🟡 = in progress, 🟢 = done)
- 🟡 MDPs that can be solved without RL (say with just plain dynamic programming)
- 🟡 Achieving parity on MDPs with VPG, plain Python
- 🔴 Achieving parity with PyTorch
- 🔴 Extending to more complex environments, migrating to `gymnasium`'s environments
  - 🔴 MDP games (FrozenLake)
  - 🔴 Continuous (CartPole)
- 🔴 Extending to LLMs by modifying the return fn to implement other algos (PPO, GRPO, ...)
  - 🔴 Modifying the RL objective to implement other algos (DPO, ...)

(How is it possible to start in the middle? I started on this with the intent of understanding REINFORCE/PPO/GRPO/DPO and realized I landed in the midst of a very complex field 😅)

