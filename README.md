# Hough Transform Line Detector from Scratch

Image filtering, edge detection and a Hough-transform line detector written in Python and NumPy **without OpenCV's built-in versions** of these functions. OpenCV is only used to read and write images and to draw the final lines.

> Assignment for *Medical Image Processing (AI420)* at GIKI, 2024. Done as a pair.

| Input | Edges | Hough accumulator | Detected lines |
|---|---|---|---|
| ![](data/img01.jpg) | ![](results/img01_01edge.png) | ![](results/img01_03hough.png) | ![](results/img01_04lines.png) |

## Pipeline

1. **`myImageFilter`**: 2-D convolution with edge padding.
2. **`myEdgeFilter`**: Gaussian smoothing, Sobel gradients, then non-maximum suppression along the gradient direction to get thin edges.
3. **Threshold** the edge magnitude.
4. **`myHoughTransform`**: every edge pixel votes in a (ρ, θ) accumulator.
5. **`myHoughLines`**: non-maximum suppression on the accumulator and the top-N peaks returned as lines.
6. **`myHoughLineSegments`** (extra credit): turns infinite lines into finite segments.

## Run

```bash
pip install numpy opencv-python
cd src
python houghScript.py        # reads ../data, writes ../results
```

`houghScript.py` is the driver script supplied with the assignment, and the `my*.py` files are the implementations. `extra_credit/` holds the line-segment version; put test images in `extra_credit/data/` before running `ec.py`.

## More results

| | |
|---|---|
| ![](results/img03_04lines.png) | ![](results/img05_04lines.png) |
| ![](results/img07_04lines.png) | ![](results/img09_04lines.png) |

The full write-up, with a parameter discussion for each image, is in [`report.pdf`](report.pdf).

**Tools:** Python, NumPy, OpenCV (I/O only)
