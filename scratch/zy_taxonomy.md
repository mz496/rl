```mermaid
flowchart LR
    rl(["<b>RL</b>"]) --> mb["<b>Model-based</b>"]
    rl --> mf["<b>Model-free</b>"]
    rl -.-> OFF

    mb --> DP
    mb --> PLAN
    mf --> VB
    mf --> PG
    mf --> AC

    subgraph DP["<b>Dynamic programming</b>"]
        bellman["Bellman equations (1957)"] --> vi["Value iteration (1957)"]
        bellman --> pi["Policy iteration (1960)"]
    end

    subgraph PLAN["<b>Planning with networks</b>"]
        ago["AlphaGo (2016)"] --> azero["AlphaZero (2017)"] --> muzero["MuZero (2019)"]
        world["World Models (2018)"]
    end

    subgraph VB["<b>Value-based</b>"]
        ql["Q-learning (1989)"] --> sarsa["SARSA (1994)"]
        ql --> dqn["DQN (2013)"]
    end

    subgraph PG["<b>Policy gradient</b>"]
        reinforce["REINFORCE (1992)"] --> rloo["RLOO (2019)"]
        reinforce --> remax["ReMax (2023)"]
        reinforce --> rpp["REINFORCE++ (2025)"]
        grpo["GRPO (2024)<br/>from PPO"] --> drgrpo["Dr. GRPO (2025)"]
        grpo --> dapo["DAPO (2025)"]
        grpo --> gspo["GSPO (2025)"]
    end

    subgraph AC["<b>Actor-critic</b>"]
        trpo["TRPO (2015)"] --> ppo["PPO (2017)"]
        a3c["A3C (2016)"] --> a2c["A2C (2017)"]
        ddpg["DDPG (2015)<br/>from DQN"] --> td3["TD3 (2018)"]
        ddpg -.-> sac["SAC (2018)"]
    end

    subgraph OFF["<b>Offline preferences</b>"]
        dpo["DPO (2023)"] --> ipo["IPO (2023)"]
        dpo --> kto["KTO (2024)"]
        dpo --> orpo["ORPO (2024)"]
        dpo --> simpo["SimPO (2024)"]
    end
```
