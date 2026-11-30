# [MRCD: Mobile Robot Campus Dataset](https://TUHH-ITL.github.io/MRCD)
<p class="codabench-cta">
  <a class="codabench-button" href="https://www.codabench.org/competitions/16114/" target="_blank" rel="noopener">
    <span>Join the MRCD-challenge on</span>
    <img src="img/codabench_logo_black.png" alt="Codabench">
  </a>
</p>

The Mobile Robot Campus Dataset (MRCD) presents a novel outdoor SLAM challenge dedicated to testing, evaluating, and developing SOTA algorithms.
Our contribution includes diverse challenging, high-frequency robot sequences collected with a wheeled delivery robot, an commnunity-driven competition for modern SLAM algorithms and a qualitive benchmark of exisiting ROS2-based SLAM algorithms available online. With MRCD, we aim to contribute to the ongoing development of SLAM algorithms highlighting existing limitations and challenges, in particular related to ROS2 implementations, and hope to address open problems, issues, and challenges in a collaborative fashion.   

![](photos_resized/laura.png#center)

## News
* **2026-11-30:** Known issue in the ZED 2 stereo calibration: the rectification (R/P) in the recorded */zed\_node/left\_raw/camera\_info* and */zed\_node/right\_raw/camera\_info* topics is wrong. An interim corrected calibration file is available, see [Known issue: ZED 2 stereo camera_info (interim)](./user-guide.md#known-issue-zed-2-stereo-camera_info-interim). Bags with corrected camera_info will follow with MRCD v2.0.

## Dataset Content
MRCD provides several ROS2 bag files that include various sensor modalities:

* 📷 HD720 30 FPS stereo frontal camera streams
* ☁️ High resolution visual frontal pointcloud
* 📷 HD720 30 FPS mono depth + colored ground-facing camera streams 
* 📏 3D spinning LiDAR
* ⬆️ High-frequent IMUs (raw accelerometer, gyroscope and magnetometer data) 
* 🛞 Odometry of our wheeled robot
* 📍 Highly accurate GPS-measurements
* 👣 Embedded discrete (+ external continuous) ground truth messages
* 🌍 High resolution large scale survey grade prior map of the campus environment
* [Docker Images](./download.md#docker-images) for Humble SOTA SLAM algorithms.

## Open-Community Benchmark Challenge
In addition to our dataset, we present the [MRCD-challenge](https://www.codabench.org/competitions/16114/), where reachers will have the opportunity to compete against eachother.

## Notes:
We are open to contributions to our dataset. Please feel free to raise an [issue](https://github.com/TUHH-ITL/MRCD/issues) or open a [discussion](https://github.com/TUHH-ITL/MRCD/discussions) on our [Github](https://github.com/TUHH-ITL/MRCD) 🙃

## Publication:
For more information, please find our publication below. If you use MRCD or reference our work, we kindly ask that you cite it as follows:

```bibtex
@article{mrcd2025,
  title={MRCD: Mobile Robot Campus Dataset for Evaluating SLAM Algorithms on Wheeled Robots},
  author={Blunder, Noel and Maroofi, Sean and Ziegenbein, Justin, and Thiel, Marko and Nguyen, Thien-Minh and Rose, Hendrik and Braun, Philipp and Jost, Jana},
  journal={8th International Conference on Control and Robotics },
  year={2026}
}
```
<!-- 
[Arxiv](https://arxiv.org/)
[Supplementary Material](https://arxiv.org/) -->

---

This work was funded by the [Federal Ministry for Digital and Transport Affairs](https://www.bmv.de/DE/Home/home.html)

<body>
    <div class="imgContainerLeft">
      <a href="https://www3.tuhh.de/itl/en/">
        <img style="float: left;" src="img/ITL_logo.png" width="250" >
      </a>
    </div>
    <div class="imgContainer">
      <a href="https://www3.tuhh.de/itl/en/">
        <img style="float: left;" src="img/TUHH_logo.png" width="140">
      </a>
    </div>
    <div class="imgContainer">
      <a href="https://www3.tuhh.de/itl/en/">
        <img style="float: left;" src="img/BMV_Logo.png" width="200">
      </a>
    </div>
</body>