# About
In this repository I have compiled all exercises marked as "Exam preparation" for the bachelor course in Image Analysis. They will be used as an example to 
create one large script I can use during the exam.

## Exam toolbox

[`exam_toolbox.py`](./exam_toolbox.py) is the consolidated reference script for methods used in the exercise solutions and exam-example notebooks. It includes image I/O, pixel and colour operations, filtering, morphology, blob analysis, PCA, classification, geometric transforms, registration, and other course topics.

From this folder, import the helpers and inspect the built-in index:

```python
import exam_toolbox as et

et.help_index()
et.exam_tips()
```

For image I/O, `read_image` uses scikit-image, `read_image_cv2` uses OpenCV and returns RGB/RGBA channel order, `read_image_pillow` uses Pillow, `read_sitk_image` preserves SimpleITK metadata, and `read_dicom` returns both the pixel array and pydicom dataset. Run `python exam_toolbox.py` to execute its synthetic-data self-tests.
