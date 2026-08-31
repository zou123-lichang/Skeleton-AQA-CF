"""Fixed data contracts for the Azure Kinect FMS dataset."""

# Azure Kinect (32 joints) -> Kinect v2 / KIMORE topology (25 joints).
# The destination order is the order used by models/graph.py::kinect25.
AZURE32_TO_KINECT25 = (
    0,   # SpineBase <- Pelvis
    1,   # SpineMid <- SpineNavel
    3,   # Neck
    26,  # Head
    5, 6, 7, 8,       # left shoulder, elbow, wrist, hand
    12, 13, 14, 15,   # right shoulder, elbow, wrist, hand
    18, 19, 20, 21,   # left hip, knee, ankle, foot
    22, 23, 24, 25,   # right hip, knee, ankle, foot
    2,                 # SpineShoulder <- SpineChest
    9, 10,             # left hand tip, thumb
    16, 17,            # right hand tip, thumb
)

KINECT25_EDGES = (
    (0, 1),
    (1, 20), (2, 20), (2, 3),
    (4, 20), (4, 5), (5, 6), (6, 7),
    (8, 20), (8, 9), (9, 10), (10, 11),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
    (21, 22), (22, 7),
    (23, 24), (24, 11),
)

EXPECTED_RAW = {
    "Experts_score.json": {
        "bytes": 123_663,
        "md5": "7c20bae2321865f93826b13cc4c6062b",
    },
    "Preprocessing files.rar": {
        "bytes": 4_835_444,
        "md5": "55289948b3e67b3c6d0a2e64731703d4",
    },
    "Skeleton_data.rar": {
        "bytes": 994_977_754,
        "md5": "cc6c1f364ad640ae2e6311362a3fa894",
    },
}

EXPECTED_SUBJECTS = 45
EXPECTED_EPISODES = 1812
EXPECTED_MOVEMENTS = 15
TARGET_FRAMES = 100
MAX_MISSING_RATE = 0.10
