# Notable runs

The short list of runs whose results matter. Folders are on the author's machine under `/persistent/experiments/HRI/bi3_traj_gen/`, and the index of every run folder there is `README.md`.

These runs used the `trips_v2` folders (the old extraction: tracks smoothed with a 0.5 s moving average) and are read with the code at `traj_gen` ee7150f. Runs on the `trips_v3` folders go under `/persistent/experiments/HRI/bi3_traj_gen/trips_v3/` and get their own table. Commits 6698001, 3177648, f2b3123 and b2aaeb7 are on `origin/archive/robot_wording_test`, not on `traj_gen`.

The findings below are scored on the `trips_v3` folders: each episode's saved path against the v3 tracks of the other agents, with the v3 real moves for the replay baseline and the real-data reference band. Those tables are in each run's `analysis_trips_v3/` (its `manifest.json` names the tool and code), and each run's `analysis/` keeps the original `trips_v2` scores.

`traj_gen` ee7150f is the last commit where the presets `pilot` and `harness_v1` reproduce these runs, and their successors `pilot_v2` and `harness_v2` keep the same setup on the new inputs, units setting and 448 px map.

Harness names: "simple harness" is the preset `pilot` (map positions, one conversation, re-plan every 2 s). "Harness" is `harness_v1` (turn-and-distance steps with the scored distances in the prompt). "+ future trajs" gives the model the other agents' actual future trajectories, and "iter check" adds the plan check against them. Real-data reference band: how far one recorded participant pair is from the others.

## Person
| Folder | Ran | Model | Finding |
| --- | --- | --- | --- |
| `20261115_pilot_52d7b27` | simple harness, 100 trips x 3 | Qwen3.8-27B | Speed, distances and contact close to real; turning angle above the reference band, except against the same trips at LAAS. [Results](https://claude.ai/artifact/1qhLpDxXLitS2Spoq71jqP) |
| `20261123_human_pilot_setup_claude_sonnet_01af90a` | simple harness, same trips | Claude Sonnet 5.5, medium | Slower than real (median 0.90 vs 1.07 m/s); contact in 14% of episodes (Qwen 6%). [Results](https://claude.ai/artifact/F11CM1dCUsaurmbYuJGUmv) |
| `20261117_human_m4a_f2b3123` | harness with the largest step stated, without and with + future trajs | Qwen3.8-27B | Walks at the 1.5 m/s cap (real 1.07); contact 8% of episodes without futures, 1% with. |
| `20261123_human_harness_rate_claude_sonnet_b2aaeb7` | harness (= `harness_v1`) | Claude Sonnet 5.5, medium | Still near the cap (median 1.50 m/s); turning above the band; contact in 15% of episodes. |

## Person, `trips_v3` folders
Scored with the code of each run's own commit. Skills: the model picks walk, pass (social force around one named agent, on a chosen side), wait or continue every 0.4 s, and code moves the person. Report: `/persistent/projects/HRI/scratchpad/bi3_skill_gen/full_study/report/REPORT.md`.

| Folder | Ran | Model | Finding |
| --- | --- | --- | --- |
| `trips_v3/20261124_pilot_v2_full_8ccccaa` | `pilot_v2` (map positions, re-plan every 0.8 s), 100 trips x 3 | Qwen3.8-27B | Speed and distances within or below the reference band; turning above it (UM, and the LAAS point estimate); contact in 2% of episodes (recorded moves 3%). |
| `trips_v3/20261124_skills_future_0dae446` | skills (`harness_v2`, `output=skills`) + future trajs, same trips | Qwen3.8-27B | W1 like the positions arm, turning inside the band at LAAS; faster than real (median 1.25 vs 1.07 m/s); contact in 19% of episodes, mostly while passing the LAAS robot. |
| `trips_v3/20261124_skills_nofuture_0dae446` | skills without future trajs, same trips | Qwen3.8-27B | Same as with future trajs (contact 19%). |

## Person, final study (620 test traversals)
The final arms, all scored with traj_gen 8472400 on the 620 test traversals (330 LAAS, 290 UM): sample 0 on all 620, and for every model arm samples 1 and 2 on the original 100 (the three arms with the recorded future were filled on 2026-12-09 from their own commits). Every arm is compared with the real person of the same traversals. D is W1(generated, comparison set) minus W1(real person, comparison set) for each feature, averaged over the sites with traversal weights. The composite is the mean of the five features' D (speed, turning, closest distance to the robot, closest distance to the other person, time on near-collision course), each divided by how much people in general vary on that feature (the comparison set's mean absolute deviation about the median; DESIGN.md, composite), so the real person is 0 and the straight line scores 0.875. Brackets are 95% paired resampling intervals. The skills arms recorded before traj_gen 8472400 (which set the current executor: 3 s horizon, no retreat, 0.3 m walk margin) are open-loop replays of their recorded replies through it (folders under `trips_v3/pass_executor_fix_20261203/method_8472400/`). "No stated speed" means the prompt states no top speed. Claude is claude-sonnet-5-5 at high effort and Qwen is Qwen3.8-27B, both with thinking. Figure, tables and scripts: `/persistent/projects/HRI/scratchpad/bi3_skill_gen/full_study/velocity_obstacle_baseline/figures_method_all_arms/`.

| Folder | Ran | Model | Finding |
| --- | --- | --- | --- |
| `trips_v3/20261209_baselines_original100_7f7f33d`, `trips_v3/20261209_baselines_new520_7f7f33d` | straight line to the goal at 1.34 m/s (the social force model's mean desired speed, as the walk), 620 traversals | none | Composite 0.875 [0.771, 0.930]. |
| `trips_v3/20261208_baselines_original100_d3e59ea`, `trips_v3/20261208_baselines_new520_d3e59ea` | velocity obstacle walk: the skills arm's walk skill toward the goal at 1.34 m/s every 0.4 s, no model, 620 traversals | none | Composite 0.293 [0.211, 0.339]. In paired differences it is closer to real than five model arms, not distinguishable from skills Qwen, positions Qwen with no stated speed and skills Claude with the future, and farther than the two Claude positions arms with no stated speed. |
| `trips_v3/20261124_pilot_v2_full_8ccccaa`, `trips_v3/20261130_gen_positions_0b036eb` | `pilot_v2` positions, speed stated, 620 traversals, 3 samples on the original 100 | Qwen3.8-27B | Composite 0.388 [0.299, 0.428]. |
| `trips_v3/20261130_claude_gen_positions_high_0b036eb` | `pilot_v2` positions, speed stated, 3 samples on the original 100 | Claude | Composite 0.440 [0.351, 0.484]. |
| `trips_v3/20261130_claude_gen_positions_future_high_0b036eb` | `pilot_v2` positions with the other agents' recorded future, speed stated, 3 samples on the original 100 | Claude | Composite 0.536 [0.452, 0.586]. The future makes it worse by +0.095 [+0.060, +0.147]. |
| `trips_v3/20261130_claude_pace_positions_high_3ff390c` | `pilot_v2` positions, no stated speed, 3 samples on the original 100 | Claude | Composite 0.196 [0.076, 0.259]. Against the stated speed: −0.244 [−0.328, −0.157]. |
| `trips_v3/20261201_pace_positions_3ff390c` | `pilot_v2` positions, no stated speed, 3 samples on the original 100 | Qwen3.8-27B | Composite 0.326 [0.190, 0.401]. Against the stated speed: −0.062 [−0.162, +0.035], not distinguishable. |
| `trips_v3/20261208_claude_positions_future_nonumber_high_8472400` | `pilot_v2` positions with the recorded future, no stated speed, 3 samples on the original 100 | Claude | Composite 0.144 [0.023, 0.208], the lowest of all arms. Its turning D is below real. Against the velocity obstacle walk: −0.149 [−0.229, −0.074]. |
| `trips_v3/20261130_skills_vo_fixed_nofuture_0b036eb`, `trips_v3/20261130_gen_skills_0b036eb` (replayed) | `harness_v2` skills, speed stated, 3 samples on the original 100 | Qwen3.8-27B | Composite 0.305 [0.217, 0.343]. |
| `trips_v3/20261130_claude_gen_skills_high_5ca3e26` (replayed) | `harness_v2` skills, speed stated, 3 samples on the original 100 | Claude | Composite 0.353 [0.265, 0.394]. |
| `trips_v3/20261130_claude_pace_skills_high_3ff390c` (replayed) | `harness_v2` skills, no stated speed, 3 samples on the original 100 | Claude | Composite 0.434 [0.309, 0.488]. |
| `trips_v3/20261208_claude_skills_future_nonumber_high_8472400` | `harness_v2` skills with the recorded future, no stated speed, 3 samples on the original 100, closed loop at traj_gen 8472400 | Claude | Composite 0.380 [0.254, 0.437]. Against the replayed arm without the future: −0.054 [−0.077, −0.033]. Against the velocity obstacle walk: +0.087 [−0.001, +0.162], not distinguishable. |

## Robot
| Folder | Ran | Model | Finding |
| --- | --- | --- | --- |
| `20261116_robot_px_f379f0c` | simple harness, 16 robot trips x 3 | Qwen3.8-27B | Reference. On six other trips (3 close encounters) only 4 of 18 episodes are contact-free. |
| `20261117_future_ablation_t17_6698001` | harness, hardest trip x 5 | Qwen3.8-27B | Contact share (time steps in contact) 0.19, no contact-free episode. |
| `20261116_robot_space_check_3177648` | harness + future trajs, and iter check, hardest trip x 5 | Qwen3.8-27B | Contact share 0.006 with futures (personal-space share 0.017); no contact in 5 of 5 with the check, 3 s slower than the real robot. |
| `20261116_robot_check_trips_6698001` | iter check harness + future trajs, six other trips x 3 | Qwen3.8-27B | No contact in 18 of 18 (simple harness: 4 of 18). The model sees the same futures it is scored on. |
