# The scoring program compute scores from:
# - The ground truth
# - The predictions made by the candidate model

###########
# IMPORTS #
###########

import json
import os
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import pandas as pd
import shutil
import glob
from sys import argv


## EVO IMPORTS
from evo.core import metrics
import evo.core.sync as sync
import evo.core.trajectory as evotraj
# Quaternion multiplication
from evo.core.transformations import quaternion_multiply as quatmult
# Conversion between quat and rotm
from evo.core.transformations import quaternion_matrix as quat2rotm_
from evo.core.transformations import quaternion_from_matrix
# Conversion between eul angles and rotm
from evo.core.transformations import euler_matrix as eul2rotm_
from evo.core.transformations import euler_from_matrix as rotm2eul_





####################
# HELPER FUNCTIONS #
####################

def makeSpline(x):
    from ceva import Ceva
    with open(x) as file:
        header = file.readline()
        # Split the string by comma
        fields = header.split(", ")
        configs = {}
        for field in fields:
            kv = field.split(": ")
            configs[kv[0]] = float(kv[1])
        return Ceva(int(configs["Order"]), configs["Dt"], configs["MinTime"], x)

def load_gtr_dataframe(gt_dir):
    gtr_logs = glob.glob(f"{gt_dir}/*/spline_log.csv", recursive=True)
    df_gtr = pd.DataFrame(gtr_logs, columns=["log"])

    # Decode the sequence name
    df_gtr["seq"] = df_gtr["log"].apply(lambda x: os.path.basename(os.path.dirname(x)))
    df_gtr["spline"] = df_gtr["log"].apply(lambda x: makeSpline(x))
    print(df_gtr["seq"])
    return df_gtr

def load_traj(path):
    # TUM format: t x y z qx qy qz qw, separated by commas or whitespace.
    # Comment lines ('#') and a header row with column names are skipped.
    rows = []
    with open(path) as file:
        for line in file:
            parts = line.replace(",", " ").split()
            if not parts or parts[0].startswith("#"):
                continue
            try:
                row = [float(p) for p in parts]
            except ValueError:
                continue # header row with column names
            if len(row) != 8:
                raise ValueError(f"expected 8 columns (t x y z qx qy qz qw), got {len(row)}")
            rows.append(row)
    data = np.array(rows).reshape(-1, 8)

    # Drop invalid rows (NaN/inf, zero quaternion) and sort by time
    qnorm = np.linalg.norm(data[:, 4:8], axis=1)
    data = data[np.all(np.isfinite(data), axis=1) & (qnorm > 1e-9)]
    data[:, 4:8] /= np.linalg.norm(data[:, 4:8], axis=1, keepdims=True)
    return data[np.argsort(data[:, 0], kind="stable")]

def calculate_metric(traj_gtr, traj_est):
    metric = metrics.APE(pose_relation=metrics.PoseRelation.translation_part)
    metric.process_data((traj_gtr, traj_est))
    return float(
        metric.get_result(ref_name="reference", est_name="estimate").stats["rmse"]
    )

def write_file(file, content):
    with open(file, 'a', encoding="utf-8") as f:
        f.write(content)


# Coversion among rotation formulisms
def eul2rotm(e0, e1, e2):
    return eul2rotm_(e0, e1, e2, 'rzyx')[0:3, 0:3]

def eul2quat(e0, e1, e2):
    return rotm2quat(eul2rotm(e0, e1, e2))

def quat2rotm(q):
    return quat2rotm_(q)[0:3, 0:3]

def quat2eul(q):
    return rotm2eul(quat2rotm(q))

def rotm2eul(M):
    return rotm2eul_(M, 'rzyx')

def rotm2quat(M):
    return quaternion_from_matrix(M)

# Converting (x y z qx qy qz qw) into T
def pose2Tf(pose):
    q = pose[0, [6, 3, 4, 5]]
    t = np.reshape(pose[0, [0, 1, 2]], (3, 1))
    return Qt2Tf(q, t)

def pose2Rt(pose):
    pose_ = np.reshape(pose, (1, 7))
    R = quat2rotm(pose_[0, [6, 3, 4, 5]])
    t = np.reshape(pose_[0, [0, 1, 2]], (3, 1))
    return R, t

def Tf2Qt(T):
    q = rotm2quat(T[0:3, 0:3])
    t = T[0:3, 3:4]
    return q, t

def Qt2Tf(q, t):
    T = np.identity(4)
    T[0:3, 0:3] = quat2rotm(q)
    T[0:3, 3:4] = t
    return T

def Rt2Tf(R, t):
    T = np.identity(4)
    T[0:3, 0:3] = R
    T[0:3, 3:4] = t
    return T

def Tf2Rt(T):
    return (T[0:3, 0:3], T[0:3, 3:4])

def tfinv(T):
    R = T[0:3, 0:3].copy()
    t = T[0:3, 3:4].copy()
    R = R.T
    t = np.dot(R, t)*(-1)
    return Rt2Tf(R, t)

def tfmult(T1, T2):
    
    R1 = T1[0:3, 0:3].copy()
    t1 = T1[0:3, 3:4].copy()

    R2 = T2[0:3, 0:3].copy()
    t2 = T2[0:3, 3:4].copy()

    R = np.dot(R1, R2)
    t = np.dot(R1, t2) + t1
    return Rt2Tf(R, t)

def resetdir(dir):
    if os.path.exists(dir):
        shutil.rmtree(dir)
    os.makedirs(dir, exist_ok=False)


def print_bar():
    print('-' * 10)


# NOT USED CURRENTLY
def make_figure(scores):
    x = None
    y = [scores[dataset] for dataset in x]
    fig, ax = plt.subplots()
    ax.bar(x, y)
    ax.set_ylabel('accuracy')
    ax.set_title('Submission results')
    return fig

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    fig_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return fig_b64


##############
# EVALUATION #
##############

# A sequence counts as completed if the estimate covers at least MIN_COVERAGE of the
# ground truth time span. Gaps between consecutive poses longer than MAX_GAP count as
# not covered, so a run that crashes or stops publishing loses that part of the sequence.
MAX_GAP = 5.0        # [s]
MIN_COVERAGE = 0.5   # fraction of the ground truth duration
MIN_POSES = 10       # minimum number of poses for a meaningful SE3 alignment
GRID_DT = 0.1        # [s] sampling of the ground truth for the penalty

def static_penalty(spline):
    # ATE of a trajectory that never moves, after the best SE3 alignment (it sits at
    # the centroid of the ground truth). Failed or diverged runs get this score:
    # they are no better than not moving at all.
    grid = np.arange(spline.minTime(), spline.maxTime(), GRID_DT)
    p_W_B = spline.getPose(grid)[:, 1:4]
    return float(np.sqrt(np.mean(np.sum((p_W_B - p_W_B.mean(axis=0))**2, axis=1))))

def coverage(test, spline):
    gaps = np.diff(test)
    return float(np.sum(gaps[gaps <= MAX_GAP]) / (spline.maxTime() - spline.minTime()))

def evaluate_seq(test, p_West_Best, q_West_Best, T_B_Best, spline):
    R_B_Best = T_B_Best[0:3, 0:3]
    q_Best_B = rotm2quat(R_B_Best.T)
    p_B_Best = T_B_Best[0:3, 3]

    # Find index of the data that are not in the interval
    inidx = (spline.minTime() <= test) & (test <= spline.maxTime())
    if np.count_nonzero(inidx) < MIN_POSES:
        raise ValueError(
            f"only {np.count_nonzero(inidx)} poses inside the ground truth time range "
            f"[{spline.minTime():.3f}, {spline.maxTime():.3f}] (timestamps must be UNIX seconds)"
        )

    # Extract the valid SE3 trajetory
    test = test[inidx]
    p_West_Best = p_West_Best[inidx, :]
    q_West_Best = q_West_Best[inidx, :]

    # Convert the Best to grountruth body
    p_West_B = np.empty_like(p_West_Best)
    q_West_B = np.empty_like(q_West_Best)
    for idx in range(len(test)):
        q_West_B[idx, :] = quatmult(q_West_Best[idx, :], q_Best_B)
        p_West_B[idx, :] = (
            p_West_Best[idx, :].T - quat2rotm(q_West_B[idx, :]) @ p_B_Best
        ).T

    # Sample the gtr
    gtr_pose_stamped = spline.getPose(test)
    tgtr = gtr_pose_stamped[:, 0]
    p_W_B = gtr_pose_stamped[:, 1:4]
    q_W_B = gtr_pose_stamped[:, [7, 4, 5, 6]]

    # Calculate the error
    
    traj_est = evotraj.PoseTrajectory3D(
        positions_xyz=p_West_B, orientations_quat_wxyz=q_West_B, timestamps=test
    )

    # Get the traj gtr
    traj_gtr = evotraj.PoseTrajectory3D(
        positions_xyz=p_W_B, orientations_quat_wxyz=q_W_B, timestamps=tgtr
    )

    # Associate (formality, we have already sampled the gtr using the measurement time)
    traj_est, traj_gtr = sync.associate_trajectories(traj_est, traj_gtr, max_diff=0.1)

    # Align the two trajectories to find the transform between the two world frames
    # (SLAM starts in its own frame, the gtr is in a global frame). SE3, no scale.
    R_W_West, p_W_West, scale = traj_est.align(traj_gtr, correct_scale=False)

    # Calculate the error
    rmse = calculate_metric(traj_gtr, traj_est)

    return (traj_est, traj_gtr, rmse, coverage(test, spline))

def evaluate_all(input_dir, gt_dir) -> tuple[dict, dict]:
    # load gt as dataframe
    df_gtr = load_gtr_dataframe(gt_dir)

    # enumerate sequences for which gt is available
    scores = dict()
    details = dict()
    for seq in sorted(df_gtr["seq"].to_list()):
        spline = df_gtr[df_gtr["seq"] == seq]["spline"].iloc[0]   # turn gt into spline
        penalty = static_penalty(spline)
        ate, cov, status = None, 0.0, ""

        try:
            path_to_traj_data = os.path.join(input_dir, f"est_{seq}.csv")
            if not os.path.exists(path_to_traj_data):
                raise ValueError(f"est_{seq}.csv is missing in the submission")
            xtrz_tf = np.eye(4)
            traj_data = load_traj(path_to_traj_data)
            ts = traj_data[:, 0]
            pose = traj_data[:, 1:4]
            quat = traj_data[:, [7, 4, 5, 6]]

            est_traj, gt_traj, ate, cov = evaluate_seq(
                test=ts,                                                # time stamps from SLAM
                p_West_Best=pose,                                       # pose estimate from SLAM
                q_West_Best=quat,                                       # quaternion estimate from SLAM
                T_B_Best=xtrz_tf,                                       # frame rotation
                spline=spline
            )
        except ValueError as e:
            status = f"failed: {e}"

        if not status and cov < MIN_COVERAGE:
            status = f"failed: covers {cov:.0%} of the sequence (minimum {MIN_COVERAGE:.0%})"
        elif not status and ate > penalty:
            status = "diverged: ATE above the standing-still penalty"

        scores[seq] = penalty if status else ate
        details[seq] = dict(score=scores[seq], ate=ate, coverage=cov, penalty=penalty, status=status or "ok")
        print(f"{seq:24s} score={scores[seq]:8.3f}  ATE={'-' if ate is None else f'{ate:.3f}':>8s}  "
              f"coverage={cov:4.0%}  {details[seq]['status']}")
    return scores, details

def details_html(details):
    rows = ""
    for seq, d in details.items():
        ate = "-" if d["ate"] is None else f"{d['ate']:.3f}"
        rows += (
            f"<tr><td>{seq}</td><td>{d['score']:.3f}</td><td>{ate}</td>"
            f"<td>{d['coverage']:.0%}</td><td>{d['penalty']:.2f}</td><td>{d['status']}</td></tr>"
        )
    return (
        "<table border='1' cellpadding='4'><tr><th>Sequence</th><th>Score [m]</th><th>ATE [m]</th>"
        "<th>Coverage</th><th>Penalty [m]</th><th>Status</th></tr>" + rows + "</table>"
        f"<p>Score = ATE (SE3-aligned, translation RMSE) if the run covers at least {MIN_COVERAGE:.0%} "
        f"of the sequence (gaps over {MAX_GAP:.0f} s do not count). Failed or diverged runs get the "
        "penalty: the ATE of a trajectory that does not move.</p>"
    )


def main():

    #########
    # PATHS #
    #########
    # Codabench calls: python3 scoring.py $input $output (/app/input, /app/output)
    root_dir = argv[1] if len(argv) > 1 else '/app/input'
    output_dir = argv[2] if len(argv) > 2 else '/app/output'
    input_dir = os.path.join(root_dir, 'res')    # Submission of the participant
    gt_dir = os.path.join(root_dir, 'ref')       # Ground truth (reference data)
    score_file = os.path.join(output_dir, 'scores.json')          # Scores
    html_file = os.path.join(output_dir, 'detailed_results.html') # Detailed feedback

    print_bar()
    print('Evaluation of SLAM.')

    # Evaluate
    scores, details = evaluate_all(input_dir, gt_dir)
    print_bar()
    print('Scoring program finished. Writing scores.')
    print(scores)
    with open(score_file, 'w', encoding="utf-8") as f:
        json.dump(scores, f)
    with open(html_file, 'w', encoding="utf-8") as f:
        f.write('<h1>Detailed results</h1>' + details_html(details))

    # Create a figure for detailed results
    # figure = fig_to_b64(make_figure(scores))
    # write_file(html_file, f'<img src="data:image/png;base64,{figure}">')

if __name__ == '__main__':
    main()
