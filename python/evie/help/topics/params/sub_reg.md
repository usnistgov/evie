+++
id = "sub_reg"
kind = "param"
title = "sub_reg: crop before segmenting"
short = "Analyze only a rectangle of each image."
category = "segmentation"
aliases = ["crop", "sub-region"]
see_also = ["keep_border"]
sources = ["SegParams.sub_reg"]
+++
Each image is cropped to the rectangle before it is segmented, so boundaries are traced only inside it.

**The two languages write the rectangle differently.** Both describe the same crop:

- **Python, the dashboard and `.evierc`**: `((row_start, row_end), (col_start, col_end))`. 0-based, end excluded, exactly like slicing an array: `img[row_start:row_end, col_start:col_end]`. In the dashboard form, type it as `[[row_start, row_end], [col_start, col_end]]`.
- **MATLAB** (`img_params.sub_reg`): `[x1 y1; x2 y2]`, two corner points. 1-based and inclusive: rows `y1:y2`, columns `x1:x2`.

For example, the crop battery micrographs get automatically (when the directory name contains `battery`) is the same pixels written two ways:
- Python: `((150, 850), (0, 1000))`, meaning 0-based rows 150–849 and columns 0–999.
- MATLAB: `[1 151; 1000 850]`, meaning 1-based columns 1–1000 and rows 151–850.

Mind the off-by-one when you carry a crop across.
