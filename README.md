# RugbyStats [WIP]

**Computer vision and performance analytics for amateur rugby.**

RugbyStats is an experimental computer vision project designed to extract meaningful match statistics from broadcast-style rugby footage, particularly recordings captured using Veo cameras.

The goal is to make advanced rugby analysis more accessible to amateur clubs by using video processing and computer vision to identify pitch markings, track the ball and ultimately extract useful match and player statistics.

The project is being developed using Python, OpenCV and AI-assisted development workflows.

## Project Goals

The long-term objective is to build a system capable of automatically analysing rugby matches and extracting structured performance data.

Key areas of development include:

- **Pitch detection:** Identify pitch boundaries and markings from broadcast footage.
- **Ball detection and tracking:** Locate and follow the rugby ball throughout a match.
- **Match event detection:** Identify scrums, lineouts, penalties and other key match events.
- **Player and team analysis:** Track player movements, tackles, carries and line breaks.
- **Performance statistics:** Convert match footage into meaningful team and individual performance metrics.

## Current Development

The project currently focuses on two core computer vision components.

### 1. Pitch Line Detection

`LineDetector.py`

Uses traditional computer vision techniques to identify rugby pitch markings.

Features include:
- Grass detection using HSV colour filtering.
- Automatic identification of the pitch region.
- Detection of faint and low-contrast pitch markings.
- Ridge filtering and morphological image processing.
- Hough line detection and segment merging.
- Filtering of false detections outside the playing surface.
- Visual overlays and debugging outputs.
- Export of detected lines to JSON.

### 2. Ball Detection and Tracking

`BallFinder.py`

Designed to identify and track the rugby ball, which can be particularly challenging in wide-angle panoramic footage.

Features include:
- Identification of potential ball candidates.
- Detection based on brightness, size, shape and contrast.
- Filtering of false positives, including player clothing and pitch markings.
- Camera movement compensation.
- Motion-based candidate scoring.
- Multi-frame ball tracking using Viterbi path optimisation.
- Handling of occlusion and periods where the ball cannot be identified.
- Visual tracking overlays and JSON output.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Computer vision | OpenCV |
| Numerical processing | NumPy |
| Progress monitoring | tqdm |
| Image processing | HSV filtering, morphological operations and Hough transforms |
| Tracking | Viterbi optimisation |

## Getting Started

### Requirements

- Python 3.9+
- OpenCV
- NumPy
- tqdm

### Installation

Clone the repository:

```bash
git clone https://github.com/NaoiseOL/RugbyStats.git
cd RugbyStats
```

Install dependencies:

```bash
pip install opencv-python numpy tqdm
```

## Input Data

The current processing scripts expect extracted match frames to be organised by match.

Expected directory structure:

```text
RugbyStats/
│
├── BallFinder.py
├── LineDetector.py
│
└── data/
    └── frames/
        └── match1/
            ├── match1_0000001.jpg
            ├── match1_0000002.jpg
            └── ...
```

Frames should be extracted from the original match footage before running the detection scripts.

## Running the Project

### Pitch Line Detection

Process 40 evenly spaced frames from each match:

```bash
python LineDetector.py
```

Process a specific match:

```bash
python LineDetector.py --match match1
```

Process every available frame:

```bash
python LineDetector.py --match match1 --sample 0
```

Process an individual image with debugging enabled:

```bash
python LineDetector.py --image data/frames/match1/match1_0001500.jpg
```

### Ball Detection and Tracking

Process 40 evenly spaced frames:

```bash
python BallFinder.py
```

Track the ball across every frame of a specific match:

```bash
python BallFinder.py --match match1 --sample 0 --overlays
```

Process an individual frame to identify potential ball candidates:

```bash
python BallFinder.py --image data/frames/match1/match1_0001500.jpg
```

## Output Data

Results are saved under the `data` directory.

### Pitch Detection

```text
data/
└── lines/
    └── match1/
        ├── lines.json
        ├── match1_0000001_lines.jpg
        └── ...
```

The JSON file contains detected pitch lines in the original image coordinates. Image overlays provide a visual representation of the detections.

### Ball Detection

```text
data/
└── ball/
    └── match1/
        ├── ball.json
        ├── match1_0000001_ball.jpg
        └── ...
```

The JSON output contains ball positions, confidence scores and tracking states, including:

- Detected
- Interpolated
- Occluded
- Lost

Visual overlays distinguish detected ball positions from other candidates and interpolated positions.

## Development Roadmap

The project is being developed incrementally, with the intention of progressing from individual computer vision components towards comprehensive match analysis.

Potential future developments include:

- [ ] Automated video ingestion and frame extraction.
- [ ] Improved pitch mapping and positional calibration.
- [ ] More robust ball tracking across full matches.
- [ ] Player detection and identification.
- [ ] Player tracking and movement analysis.
- [ ] Detection of tackles, carries and line breaks.
- [ ] Automatic identification of scrums, lineouts and penalties.
- [ ] Team possession and territory statistics.
- [ ] Match timelines and visual analytics dashboard.
- [ ] Exportable match reports and performance statistics.

## Development Philosophy

RugbyStats is an iterative research and development project exploring how computer vision and AI-assisted development can make detailed rugby performance analysis accessible to the amateur game.

Development combines traditional computer vision techniques, experimentation with image-processing algorithms and the use of large language models as development tools.

The emphasis is on building and validating individual components before combining them into a comprehensive match-analysis system.

## Status

<escape>🚧</escape> **Active development – experimental**

The current implementation focuses on pitch-line detection and ball detection/tracking. Automated match-event recognition and comprehensive player statistics remain longer-term objectives.

## License

No license has currently been specified. Please contact the repository owner regarding permissions for use and distribution.
