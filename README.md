<img src="./fig2.png" width="400px"></img>

## Supermimic - Pytorch

Unofficial implementation of [Supermimic, Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://supermimic.github.io/), from Qiayuan Liao et al. of Berkeley

I really like this paper. It deserves all the hype

## Install

```bash
$ pip install supermimic-pytorch
```

## Usage

```python
import torch
from torch import nn
from x_mlps_pytorch import MLP
from supermimic_pytorch import WorldModel, WorldModelTrainer, SuperMimic

world_model = WorldModel(
    dim_state = 71,
    dim_action = 29,
    dim_sim_context = 33
)

wm_trainer = WorldModelTrainer(world_model)

actor = MLP(71 + 71, 2048, 1024, 512, 256, 29, activation = nn.GELU())

supermimic = SuperMimic(
    actor = actor,
    world_model = world_model,
    observation_noise_scale = 0.05
)

# logged transitions from any non-differentiable simulator

state = torch.randn(4, 71)
sim_context = torch.randn(4, 33)
logged_actions = torch.randn(4, 32, 29)
logged_next_states = torch.randn(4, 32, 71)
logged_terminals = torch.randint(0, 2, (4, 32)).float()

# fit world model autoregressively on k = 32 window (AdamW with weight decay on 2D+ weights)

wm_loss = wm_trainer(
    state,
    logged_actions,
    logged_next_states,
    sim_context = sim_context,
    next_terminals = logged_terminals
)

# imagine H = 32 steps through frozen world model and train actor via bptt

goals = torch.randn(4, 33, 71)

rollout = supermimic(
    state,
    sim_context = sim_context,
    actor_goals = goals,
    num_rollout_timesteps = 32
)

rewards = -(rollout.states[:, 1:] - goals[:, :-1]).square().mean(dim = -1)

actor_loss = supermimic.actor_loss(
    rewards,
    rollout.terminals
)

actor_loss.backward()
```

## Experiments

Toy `HalfCheetah-v5` experiment - trains an `x-ppo` expert, then tracks an 8-dim pose subset (no velocities or task reward) through the learned world model

```bash
$ uv run train_cheetah.py
```

<img src="./assets/cheetah/cheetah_expert_vs_supermimic.webp" width="500px"></img>

<img src="./assets/cheetah/cheetah_convergence.png" width="500px"></img>

[RUKA-v2](https://github.com/ruka-hand-v2/RUKA-v2) hand experiment - tracks real human hand motion under MuJoCo torque control

```bash
$ uv run train_ruka_hand.py
```

<img src="./assets/ruka/human_vs_ruka_supermimic.webp" width="700px"></img>

<img src="./assets/ruka/ruka_convergence.png" width="500px"></img>

Video-to-[RUKA-v2](https://github.com/ruka-hand-v2/RUKA-v2) hand retargeting with [WiLoR](https://arxiv.org/abs/2409.12259) - extracts 3D hand keypoints directly from raw RGB video(s) and trains a SuperMimic policy

```bash
$ uv run train_video_ruka.py
```

Or pass a video or folder of videos:

```bash
$ uv run train_video_ruka.py --videos path/to/hand.mp4
$ uv run train_video_ruka.py --videos path/to/videos
```

[Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) quadruped experiment - tracks held-out real German Shepherd motion capture under MuJoCo rigid-body ground contact physics

```bash
$ uv run train_unitree_dog.py
```

<img src="./assets/go2/dog_vs_go2_supermimic.webp" width="700px"></img>

<img src="./assets/go2/go2_convergence.png" width="500px"></img>

[MicroDuck](https://github.com/pollen-robotics/microduck) bipedal experiment - learns a walking gait from scratch (no reference mocap, CPG, or phase clock) with a deployable proprioceptive actor, converging in ~5 minutes (~80k env steps). Pass `--use_contact_aux` for 2-foot anticipatory contact prediction (`0.40s` lookahead):

```bash
$ uv run train_microduck.py

# with 2-foot anticipatory contact prediction (0.40s lookahead)
$ uv run train_microduck.py --use_contact_aux
```

<a href="./assets/microduck/microduck_supermimic.mp4"><img src="./assets/microduck/microduck_supermimic.webp" width="500px"></img></a>

<img src="./assets/microduck/microduck_convergence.png" width="700px"></img>

MicroDuck rugged terrain - trains across 5 procedural rugged terrains (`stairs`, `rough_blocks`, `ridges`, `slopes`, `mixed`) single-stage purely with SuperMimic WM-BPTT + anticipatory contact prediction (zero PPO, CPG, or mocap). Toggle `--use_vision=True` (default) for single-stage asymmetric actor-critic with a 2-eye `48x32` stereo RGB [VisionSimba](https://pypi.org/project/x-mlps-pytorch/) actor (epipolar cost volume + LoNG-style dense heightmap reconstruction `L_rec` and early sensing curriculum: `5.7–6.1 mm` elevation MAE, `+1.25 m` mean distance, `82–88%` unseen survival), or `--use_vision=False` for ground-truth local LiDAR on both actor and critic (`+1.41 m`, `97%` unseen survival):

```bash
$ uv run train_microduck_rugged.py train --use_vision=True
$ uv run train_microduck_rugged.py train --use_vision=False
$ uv run train_microduck_rugged.py render_comparison
```

<a href="./assets/microduck/microduck_rugged_comparison.mp4"><img src="./assets/microduck/microduck_rugged_comparison.webp" width="700px"></img></a>

<a href="./assets/microduck/microduck_rugged_stereo.mp4"><img src="./assets/microduck/microduck_rugged_stereo.webp" width="700px"></img></a>

<img src="./assets/microduck/microduck_rugged_stereo_convergence.png" width="700px"></img>

MicroDuck stand-up - recovers 4/4 (sitting, prone, side, supine) into a flat-footed, calm neutral stance (`11.5–11.6 cm`) without post-standup hopping. Pass `--use_contact_aux` to `train_microduck_standup.py` for 8-body anticipatory contact prediction (`2` feet + shins, hips, trunk, head; `0.40s` lookahead):

```bash
$ uv run train_microduck_standup.py --use_contact_aux
```

<a href="./assets/microduck/microduck_standup.mp4"><img src="./assets/microduck/microduck_standup.webp" width="700px"></img></a>

MicroDuck 360° vision dodgeball - mounts 8 equidistant spider-eye cameras around the head (`10x80` circular panorama) to evade `120 g` dodgeballs thrown from random 360° directions using SuperMimic WM-BPTT + `NeuralSpiderCam` and 4-channel anticipatory contact prediction (`2` feet + `ball_hit`, `ball_near`; `0.64s` lookahead):

```bash
$ uv run train_microduck_dodge.py --use_contact_aux
```

<a href="./assets/microduck/microduck_dodge.mp4"><img src="./assets/microduck/microduck_dodge.webp" width="700px"></img></a>

MicroDuck stereo head-search (`look_ball`) - trains a recurrent 2-eye stereo GRU skill (`microduck_skills/look_ball.py`) with `AR(1)` correlated PPO exploration and a minimal gaze-lock + stillness + balance reward so the duck emergently swivels its head to find and track an out-of-FOV ball while keeping its body and feet planted:

```bash
$ uv run train_microduck_skill.py train --task look_ball --algo ppo --use_contact_aux=False
$ uv run train_microduck_skill.py eval_skill --task look_ball
```

<a href="./assets/microduck/microduck_look_ball.mp4"><img src="./assets/microduck/microduck_look_ball.webp" width="700px"></img></a>

MicroDuck backward walking (`backwalk`) - trains a proprioceptive backward-walking skill (`microduck_skills/backwalk.py`) from scratch with SuperMimic WM-BPTT + 2-foot anticipatory contact prediction (`0.94 m` mean backward travel across straight and curved commands, `0.038 m/s` velocity MAE, `100%` survival, `98.4%` flat soles; also supports `--task gait --bidirectional=True` or `train_microduck.py --backwards`):

```bash
$ uv run train_microduck_skill.py train --task backwalk --algo supermimic
$ uv run train_microduck_skill.py eval_skill --task backwalk
```

<a href="./assets/microduck/microduck_backwalk.mp4"><img src="./assets/microduck/microduck_backwalk.webp" width="700px"></img></a>

### MicroDuck 1v1 Self-Play Soccer

1v1 stereovision soccer self-play (`train_microduck_soccer.py`) - trains a 2.5 Hz onboard-only 2-eye stereo GRU commander over 9 MicroDuck skills (`sprint`, `standup`, `kick`, `strafe`, `chase_ball`, `dribble`, `orbit_ball`, `spin`, `look_ball`) with `SuperMimic` macro world-model BPTT, `x-ppo` HPO, and an Elo-PFSP self-play league:

```bash
$ uv run train_microduck_skill.py train --task chase_ball --algo ppo --warmstart_from ./skills/gait
$ uv run train_microduck_soccer.py harden_skills
$ uv run train_microduck_soccer.py train
```

<a href="./assets/microduck/microduck_soccer.mp4"><img src="./assets/microduck/microduck_soccer.webp" width="700px"></img></a>

### Asimov-1

[Asimov-1](https://github.com/asimovinc/asimov-1) 25-DoF (`1.2 m`, `35 kg`) humanoid gait from scratch, using the open-sourced assets from the [Menlo Research](https://asimov.inc) team in Singapore - trains a deployable proprioceptive actor (no mocap, CPG, phase clock, or Raibert heuristic) with SuperMimic WM-BPTT + 2-foot anticipatory contact prediction, with a preliminary gait emerging within 8 minutes (`100%` survival, `+4.01 m` over 8s, `70 mm` clearance, `95%` flat soles). Auto-fetches the assets and saves `asimov-gait.pt` and rollout videos:

```bash
$ uv run train_asimov.py
```

<a href="./assets/asimov/asimov_gait.mp4"><img src="./assets/asimov/asimov_gait.webp" width="500px"></img></a>

<img src="./assets/asimov/asimov_convergence.png" width="700px"></img>

Asimov-1 full-ROM squats - trains a deployable proprioceptive actor from scratch with SuperMimic WM-BPTT + 4-channel heel/toe lift-off anticipation to perform continuous complete squats across the full mechanical range of motion with bottom and straight-leg lockout holds (`12` complete reps in 8s, `0°–89°` knee, `92°` hip, `21.3 cm` vertical travel, `100%` survival, `99.9%` flat soles):

```bash
$ uv run train_asimov_squat.py
```

<a href="./assets/asimov/asimov_squat.mp4"><img src="./assets/asimov/asimov_squat.webp" width="500px"></img></a>

<img src="./assets/asimov/asimov_squat_convergence.png" width="700px"></img>

Asimov-1 rolling sphere balance (`train_asimov_ball.py`) - trains a humanoid policy from scratch to balance and roll forward/backward on a `0.40 m` (`15 kg`) sphere using SuperMimic co-trained PPO + PCGrad(WM-BPTT), PopArt value normalization, 2-foot anticipatory contact prediction, minimal-action economy, and a 3-stage curriculum with biomechanical + critic-gradient (`-∇V`) adversarial throws of physical `1.6–2.5 kg` spheres and tumbling cubes aimed at both the humanoid (`torso`, `pelvis`) and the rolling circus sphere underneath (`100%` clean 3-mode & 14s routine survival, `1.14 cm` mean CoM-over-apex precision, `97.5%` sole-tangent alignment, `+1.13 m` forward roll over 7s, `99.4%` survival on the 14s projectile routine absorbing `10/10` direct hits [`6` humanoid + `4` sphere] and `59.6%` across the 7s `~5 m/s` projectile barrage). Self-contained; auto-fetches assets and saves `asimov-ball.pt` in project root:

```bash
$ uv run train_asimov_ball.py
```

<a href="./assets/asimov/asimov_ball.mp4"><img src="./assets/asimov/asimov_ball.webp" width="500px"></img></a>

<a href="./assets/asimov/asimov_ball_pushed.mp4"><img src="./assets/asimov/asimov_ball_pushed.webp" width="500px"></img></a>

<img src="./assets/asimov/asimov_ball_convergence.png" width="700px"></img>

### Wonik Allegro

[Wonik Allegro](https://github.com/google-deepmind/mujoco_menagerie/tree/main/wonik_allegro) 6-DoF SE(3) in-hand rotation from scratch - co-trains PPO + PCGrad(WM-BPTT), then polishes with pure PPO (`cube`: `ret 152.7` / `+3.87` mean revs at `100%` survival vs `+1.20` for pure PPO in `1.4M` steps). Pass `--distill-vision` to distill into a 3-camera `48x48` [VisionSimba](https://pypi.org/project/x-mlps-pytorch/) student via [DaggerDistiller](https://pypi.org/project/x-ppo/) (`+3.87` revs, `100%` survival in `107k` steps), or `--shape` for additional polyhedra (`icosahedron` `+5.31`, `tri_prism` `+2.86`, `tetrahedron` `+2.29`, all `100%` survival):

```bash
$ uv run train_allegro_rotate.py
$ uv run train_allegro_rotate.py --distill-vision
$ uv run train_allegro_rotate.py --shape tetrahedron   # cube | tri_prism | tetrahedron | octahedron | dodecahedron | icosahedron
```

<a href="./assets/allegro/allegro_ppo_vs_cotrain.mp4"><img src="./assets/allegro/allegro_ppo_vs_cotrain.webp" width="700px"></img></a>

<a href="./assets/allegro/allegro_vision_student.mp4"><img src="./assets/allegro/allegro_vision_student.webp" width="700px"></img></a>

<a href="./assets/allegro/allegro_icosahedron.mp4"><img src="./assets/allegro/allegro_icosahedron.webp" width="350px"></img></a>

<img src="./assets/allegro/allegro_convergence.png" width="700px"></img>

## Citations

```bibtex
@misc{liao2026supermimicscalinghumanoidwholebody,
    title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
    author  = {Qiayuan Liao and Yiyang Shao and Junfeng Long and Kevin Zakka and Roberto Horowitz and Pieter Abbeel and Koushil Sreenath},
    year    = {2026},
    eprint  = {2610.28480},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.28480},
}
```

```bibtex
@misc{xu2022acceleratedpolicylearningparallel,
    title   = {Accelerated Policy Learning with Parallel Differentiable Simulation},
    author  = {Jie Xu and Viktor Makoviychuk and Yashraj Narang and Fabio Ramos and Wojciech Matusik and Animesh Garg and Miles Macklin},
    year    = {2022},
    eprint  = {2204.07137},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2204.07137},
}
```

```bibtex
@misc{georgiev2025pwmpolicylearningmultitask,
    title    = {PWM: Policy Learning with Multi-Task World Models},
    author   = {Ignat Georgiev and Varun Giridhar and Nicklas Hansen and Animesh Garg},
    year     = {2025},
    eprint   = {2407.02466},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url      =  {https://arxiv.org/abs/2407.02466},
}
```

```bibtex
@article{Peng2021AMPAM,
    title   = {AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control},
    author  = {Xue Bin Peng and Ze Ma and Pieter Abbeel and Sergey Levine and Angjoo Kanazawa},
    year    = {2021},
    eprint  = {2104.02180},
    archivePrefix = {arXiv},
    primaryClass = {cs.GR},
    url     = {https://arxiv.org/abs/2104.02180},
}
```

```bibtex
@misc{gladstone2026explorativemodelingunlockingpretraining,
    title   = {Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End Generation},
    author  = {Alexi Gladstone and Heng Ji and Yilun Du},
    year    = {2026},
    eprint  = {2607.27372},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2607.27372},
}
```

```bibtex
@misc{jia2025antitheticnoisediffusionmodels,
    title   = {Antithetic Noise in Diffusion Models},
    author  = {Jing Jia and Sifan Liu and Bowen Song and Wei Yuan and Liyue Shen and Guanyang Wang},
    year    = {2025},
    eprint  = {2506.06185},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2506.06185},
}
```

```bibtex
@misc{zorin2025rukarethinkingdesignhumanoid,
    title   = {RUKA: Rethinking the Design of Humanoid Hands with Learning},
    author  = {Anya Zorin and Irmak Guzey and Billy Yan and Aadhithya Iyer and Lisa Kondrich and Nikhil X. Bhattasali and Lerrel Pinto},
    year    = {2025},
    eprint  = {2504.13165},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2504.13165},
}
```

```bibtex
@misc{liu2026rukav2tendondrivenopensource,
    title   = {Ruka-v2: Tendon Driven Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning},
    author  = {Xinqi Lucas Liu and Ruoxi Hu and Alejandro Ojeda Olarte and Zhuoran Chen and Kenny Ma and Charles Cheng Ji and Lerrel Pinto and Raunaq Bhirangi and Irmak Guzey},
    year    = {2026},
    eprint  = {2603.26660},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2603.26660},
}
```

```bibtex
@inproceedings{peng2020learningagileroboticlocomotion,
    title     = {Learning Agile Robotic Locomotion Skills by Imitating Animals},
    author    = {Xue Bin Peng and Erwin Coumans and Tingnan Zhang and Tsang-Wei Edward Lee and Jie Tan and Sergey Levine},
    booktitle = {Robotics: Science and Systems (RSS)},
    year      = {2020},
    eprint    = {2004.00784},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url       = {https://arxiv.org/abs/2004.00784},
}
```

```bibtex
@article{tessler2024maskedmimic,
    title   = {MaskedMimic: Unified Physics-Based Character Control Through Masked Motion Inpainting},
    author  = {Chen Tessler and Yunrong Guo and Ofir Nabati and Gal Chechik and Xue Bin Peng},
    journal = {ACM Transactions on Graphics (TOG)},
    volume  = {43},
    number  = {6},
    year    = {2024},
    eprint  = {2409.14393},
    archivePrefix = {arXiv},
    primaryClass = {cs.GR},
    url     = {https://arxiv.org/abs/2409.14393},
}
```

```bibtex
@misc{dang2026trustwhatrepeats,
    title   = {Trust What Repeats: Capped World-Model Policy Gradients for Humanoid Motion Tracking},
    author  = {Xuzhe Dang and Stefan Edelkamp},
    year    = {2026},
    eprint  = {2611.27648},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2611.27648},
}
```

```bibtex
@inproceedings{hansen2024tdmpc2,
    title     = {TD-MPC2: Scalable, Robust World Models for Continuous Control},
    author    = {Nicklas Hansen and Hao Su and Xiaolong Wang},
    booktitle = {International Conference on Learning Representations (ICLR)},
    year      = {2024},
    eprint    = {2310.16828},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2310.16828},
}
```

```bibtex
@inproceedings{sanchezgonzalez2020learning,
    title     = {Learning to Simulate Complex Physics with Graph Networks},
    author    = {Alvaro Sanchez-Gonzalez and Jonathan Godwin and Tobias Pfaff and Rex Ying and Jure Leskovec and Peter Battaglia},
    booktitle = {International Conference on Machine Learning (ICML)},
    year      = {2020},
    eprint    = {2002.09405},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2002.09405},
}
```

```bibtex
@misc{luo2026handson,
    title   = {HandsOn: A Large-Scale Simulation Benchmark for Generalizable Dexterous Manipulation},
    author  = {Tianwei Luo and Yiming He and Hongjin Wu and Ting Pan and Debin Ren and Haorui Guo and Junlin Yang and Yuxin Zuo and Zhehao Kou and Kaisen Yang and Zhuoqun Lai and Yi Ding and Jiale Yu and Yuchen Zhang and Zijie Qiu and Haozhan Li and Ning Ding},
    year    = {2026},
    eprint  = {2610.26765},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.26765},
}
```

```bibtex
@inproceedings{fang2025worldmodelgeneralization,
    title     = {Towards Unraveling and Improving Generalization in World Models},
    author    = {Qiaoyi Fang and Weiyu Du and Hang Wang and Junshan Zhang},
    booktitle = {Conference on Parsimony and Learning (CPAL)},
    year      = {2025},
    eprint    = {2501.00195},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2501.00195},
}
```

```bibtex
@inproceedings{yu2020mopo,
    title     = {MOPO: Model-based Offline Policy Optimization},
    author    = {Tianhe Yu and Garrett Thomas and Lantao Yu and Stefano Ermon and James Zou and Sergey Levine and Chelsea Finn and Tengyu Ma},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    volume    = {33},
    pages     = {14129--14142},
    year      = {2020},
    eprint    = {2005.13239},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2005.13239},
}
```

```bibtex
@misc{li2026uncertaintyawareroboticworldmodel,
    title   = {Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots},
    author  = {Chenhao Li and Andreas Krause and Marco Hutter},
    year    = {2026},
    eprint  = {2504.16680},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2504.16680},
}
```

```bibtex
@misc{mozer2026recirculation,
    title   = {Recirculation},
    author  = {Michael C. Mozer and Shoaib Ahmed Siddiqui and Danny Sawyer and Sunny Sanyal and Rosanne Liu},
    year    = {2026},
    eprint  = {2608.17981},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2608.17981},
}
```

```bibtex
@misc{liu2026wmloco,
    title   = {World-Model-Augmented Visual Locomotion for Humanoids on Foothold-Constrained Terrain},
    author  = {Yuxi Liu and Lijun Han and Ziming Wang and Ao Zhang and Cong Yang and Wei Sui},
    year    = {2026},
    eprint  = {2609.02542},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2609.02542},
}
```

```bibtex
@inproceedings{gu2024dwl,
    title     = {Advancing Humanoid Locomotion: Mastering Challenging Terrains with Denoising World Model Learning},
    author    = {Xinyang Gu and Yen-Jen Wang and Xiang Zhu and Chengming Shi and Yanjiang Guo and Yichen Liu and Jianyu Chen},
    booktitle = {Robotics: Science and Systems (RSS)},
    year      = {2024},
    eprint    = {2408.14472},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url       = {https://arxiv.org/abs/2408.14472},
}
```

```bibtex
@inproceedings{potamias2025wilor,
    title     = {WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild},
    author    = {Rolandos Alexandros Potamias and Jinglei Zhang and Jiankang Deng and Stefanos Zafeiriou},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2025},
    eprint    = {2409.12259},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url       = {https://arxiv.org/abs/2409.12259},
}
```

```bibtex
@inproceedings{yu2020pcgrad,
    title     = {Gradient Surgery for Multi-Task Learning},
    author    = {Tianhe Yu and Saurabh Kumar and Abhishek Gupta and Sergey Levine and Karol Hausman and Chelsea Finn},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    volume    = {33},
    pages     = {5824--5836},
    year      = {2020},
    eprint    = {2001.06782},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2001.06782},
}
```

```bibtex
@misc{yang2026pacman,
    title   = {PAC-MAN: Perception-Aware CBF-RL for Whole-Body Safety in Humanoid Dodgeball},
    author  = {Lizhi Yang and Junheng Li and Aaron D. Ames},
    year    = {2026},
    eprint  = {2607.28623},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2607.28623},
}
```

```bibtex
@misc{zhang2026humanoiddodgeball,
    title   = {Humanoid Dodgeball: Learning Fast Dynamic Obstacle Avoidance Motions for Humanoids},
    author  = {Aoqian Zhang and Chunzheng Wang and Haoran Chen},
    year    = {2026},
    eprint  = {2610.40003},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.40003},
}
```

```bibtex
@misc{tian2026agilehumanoiddodgeball,
    title   = {Learning Agile Humanoid Dodgeball with Onboard Monocular Vision},
    author  = {Feng Tian and Yulin An and Chenhao Li and Matthias Heyrman and Marco Hutter},
    year    = {2026},
    eprint  = {2611.01197},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2611.01197},
}
```

```bibtex
@misc{menlo2026asimov1,
    title        = {Asimov 1: Open-Source Humanoid Robot},
    author       = {{Menlo Research / Asimov Inc.}},
    year         = {2026},
    howpublished = {\url{https://github.com/asimovinc/asimov-1}},
}
```

```bibtex
@inproceedings{vanhasselt2016popart,
    title     = {Learning values across many orders of magnitude},
    author    = {Hado van Hasselt and Arthur Guez and Matteo Hessel and Volodymyr Mnih and David Silver},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    volume    = {29},
    pages     = {4287--4295},
    year      = {2016},
    eprint    = {1602.07714},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/1602.07714},
}
```
