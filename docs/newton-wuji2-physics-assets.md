# Asset credits for Newton/Wuji2 physical replay

The physics runtime reconstructs each recording-era scene from hash-verified
files. Tasks can use both MJCF and USD assets. The original licensing and
attribution terms apply to the meshes, materials and textures in those scenes.
[HandsOn asset tree](https://github.com/TsinghuaC3I/HandsOn/tree/d78ebd8b8a0dd25b6f530415213a843a451ecf85/handson/handson/sim/envs/xmls)

The public HandsOn USD asset directories and task packages carry additional
notices for the articulated objects, kitchen props and benchmark scenes used
by the other recordings. For example, the door task includes the Helindu door
handle license, and the sink task includes credits for its brush, dispenser,
bottle and sponge. Scene placement and collision geometry depend on the
collector revision listed for the episode.
[USD scenes](https://github.com/TsinghuaC3I/HandsOn/tree/d78ebd8b8a0dd25b6f530415213a843a451ecf85/handson/handson/sim/envs/usd) ·
[Door assets](https://github.com/TsinghuaC3I/HandsOn/tree/d78ebd8b8a0dd25b6f530415213a843a451ecf85/taskdev/tasks/p0_02_hold_lever_open_latched_door/assets) ·
[Sink assets](https://github.com/TsinghuaC3I/HandsOn/tree/d78ebd8b8a0dd25b6f530415213a843a451ecf85/taskdev/tasks/bench320_hs005_sink_bottle_stabilized_scrub/assets) ·
[HandsOn notice](https://github.com/TsinghuaC3I/HandsOn/blob/d78ebd8b8a0dd25b6f530415213a843a451ecf85/NOTICE)

| Asset | Source and modifications |
| --- | --- |
| A01 fruit and other objects in `lightwheel_ycb/` | Lightwheel-YCB by **LightwheelAI**, based on the YCB Benchmarks Object and Model Set. HandsOn uses a selection of its visual meshes, collision meshes and textures in collector-authored MJCF scenes. The replay uses the same file bytes as the public HandsOn assets. LightwheelAI licenses its work under **CC BY-NC 4.0**. [Lightwheel-YCB](https://github.com/LightwheelAI/Lightwheel-YCB/tree/03312c5d12b75e70c692fa341d683f5aabab1d99) · [License](https://creativecommons.org/licenses/by-nc/4.0/) |
| A01 bucket and C05 display and mouse | The recorded scenes use the HandsOn versions of these meshes and materials, including the optimized bucket visuals. The bucket and display directories retain their original model metadata and mobility descriptions. SAPIEN's PartNet-Mobility terms cover noncommercial research and education, and require colleagues receiving access to agree to the terms first. The collector supplies no independent upstream attribution for the mouse meshes. [Bucket metadata](https://github.com/TsinghuaC3I/HandsOn/blob/d78ebd8b8a0dd25b6f530415213a843a451ecf85/handson/handson/sim/envs/xmls/bucket/meta.json) · [Display metadata](https://github.com/TsinghuaC3I/HandsOn/blob/d78ebd8b8a0dd25b6f530415213a843a451ecf85/handson/handson/sim/envs/xmls/display/meta.json) · [SAPIEN dataset terms](https://sapien.ucsd.edu/about) |
| B03 peg and socket | The two OBJ meshes and accompanying material match the IndustReal 8 mm round peg and tray insert in NVIDIA Isaac Gym Environments. HandsOn's MJCF supplies the scene placement and physical parameters. NVIDIA lists its custom peg and hole assets under the Isaac Gym Environments BSD-3-Clause license. [IndustReal meshes](https://github.com/isaac-sim/IsaacGymEnvs/tree/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/industreal/mesh/industreal_pegs) · [Asset acknowledgments](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/licenses/factory-acknowledgments.txt) · [License](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/LICENSE.txt) |
| Table appearance | The 50 texture paths used by the runtime match public HandsOn files. At 43 of those paths the PNG also matches a robosuite texture byte for byte. Robosuite credits the Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab. The collector provides no separate upstream attribution for the other seven texture paths. [Robosuite textures](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/assets/textures) · [License](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/LICENSE) |

The arm and hand assets retain the ROKAE and Wuji source records and license
notices distributed with HandsOn. The two Wuji Hand 2 beta1 URDFs used by the
collector match Wuji Technology's MIT-licensed upstream left and right URDFs
byte for byte. For the B03 wrist collider, the collector used CoACD to decompose
the wrist-camera flange STL into 16 convex parts and stored the result in
`wrist_fisheye_flange_assembly_collision_parts.npz`.
[Robot asset sources and notices](https://github.com/TsinghuaC3I/HandsOn/blob/d78ebd8b8a0dd25b6f530415213a843a451ecf85/docs/robot-assets.md) · [Wuji Hand 2 upstream URDFs](https://github.com/wuji-technology/wuji-description/tree/8271644a78d69ed9a4adcf9165d882c64ad33dfa/hand2/hand2_beta1/body/urdf)
