"""Generate PowerPoint user guide for X-Ray IC Package Inspection System."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Monokai Pro colors
BG_DARK = RGBColor(0x2D, 0x2A, 0x2E)
BG_PANEL = RGBColor(0x38, 0x35, 0x39)
ACCENT = RGBColor(0xFF, 0xD8, 0x66)
GREEN = RGBColor(0xA9, 0xDC, 0x76)
RED = RGBColor(0xFF, 0x61, 0x88)
ORANGE = RGBColor(0xFC, 0x98, 0x67)
PURPLE = RGBColor(0xAB, 0x9D, 0xF2)
WHITE = RGBColor(0xFC, 0xFC, 0xFA)
GRAY = RGBColor(0x93, 0x90, 0x93)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def set_slide_bg(slide, color=BG_DARK):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_text(slide, text, left, top, width, height, font_size=36, color=ACCENT, bold=True, alignment=PP_ALIGN.LEFT):
    txBox = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = "Segoe UI"
    p.alignment = alignment
    return txBox


def add_body_text(slide, text, left, top, width, height, font_size=16, color=WHITE):
    txBox = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Segoe UI"
        p.space_after = Pt(6)
    return txBox


def add_panel(slide, left, top, width, height, fill_color=BG_PANEL):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def emu(inches):
    return int(Inches(inches))


# =============================================
# Slide 1: Title
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
set_slide_bg(slide)

add_panel(slide, emu(0.5), emu(1.5), emu(12.3), emu(4.5))
add_title_text(slide, "X-Ray IC Package Inspection System", emu(1), emu(1.8), emu(11), emu(1), font_size=44, alignment=PP_ALIGN.CENTER)
add_title_text(slide, "User Guide", emu(1), emu(2.8), emu(11), emu(0.8), font_size=28, color=WHITE, bold=False, alignment=PP_ALIGN.CENTER)

features = [
    "QFN Package X-Ray Defect Detection",
    "Traditional CV + Hybrid RF Analysis",
    "Auto Run with LOT Management",
    "AI Learning & Retraining",
]
y = emu(4.0)
for feat in features:
    add_body_text(slide, feat, emu(4), y, emu(6), emu(0.5), font_size=16, color=GREEN)
    y += emu(0.45)

add_body_text(slide, "Version 1.0  |  Monokai Pro Theme", emu(1), emu(6.5), emu(11), emu(0.5), font_size=14, color=GRAY)

# =============================================
# Slide 2: Overview
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "System Overview", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Left panel - Defect Types
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Defect Types", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

defects = [
    ("Reject_Epoxy (Touch Wall)", RED, "Epoxy resin touches or nearly touches the lead tips.\nMost severe defect - causes short circuits."),
    ("Reject_Marginal", ORANGE, "Epoxy gap is below safe threshold but not touching.\nRisk of thermal expansion failure."),
    ("Reject_SealVoid", PURPLE, "Void detected in seal ring area.\nCompromises package hermeticity."),
    ("Good", GREEN, "All measurements within acceptable range.\nPackage passes inspection."),
]
y = emu(2.5)
for name, color, desc in defects:
    add_body_text(slide, name, emu(1.0), y, emu(5), emu(0.4), font_size=16, color=color)
    add_body_text(slide, desc, emu(1.0), y + emu(0.35), emu(5), emu(0.7), font_size=12, color=GRAY)
    y += emu(1.1)

# Right panel - Approaches
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Analysis Approaches", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

approaches = [
    ("Traditional CV", ACCENT, "Rule-based measurement using:\n- 7 multi-line epoxy gap scan\n- Ring zone void detection\n- Configurable thresholds"),
    ("Hybrid RF", GREEN, "Machine Learning classification using:\n- Random Forest classifier\n- Extracted image features\n- Trainable with corrected labels"),
    ("Decision Mode", ORANGE, "Majority vote of both approaches:\n- Strict mode: tie = Reject\n- Severity: Epoxy > SealVoid > Marginal"),
]
y = emu(2.5)
for name, color, desc in approaches:
    add_body_text(slide, name, emu(7.3), y, emu(5), emu(0.4), font_size=16, color=color)
    add_body_text(slide, desc, emu(7.3), y + emu(0.35), emu(5), emu(1), font_size=12, color=GRAY)
    y += emu(1.4)

# =============================================
# Slide 3: Getting Started - Open Images
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Getting Started: Open Images", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Steps panel
add_panel(slide, emu(0.5), emu(1.5), emu(12.3), emu(5.3))

steps = [
    ("Step 1: Open Folder", ACCENT, "Click [Open Folder] or press F1\nSelect the folder containing X-ray images (.jpg, .png, .bmp)"),
    ("Step 2: Navigate Images", WHITE, "Use [Prev] / [Next] buttons or Left/Right arrow keys\nImage counter shows current position (e.g., 3/25)"),
    ("Step 3: Zoom & Pan", WHITE, "Mouse wheel to zoom in/out\nClick and drag to pan the image\nDouble-click to reset zoom"),
]

y = emu(2.0)
for title, color, desc in steps:
    add_body_text(slide, title, emu(1.0), y, emu(10), emu(0.5), font_size=20, color=color)
    add_body_text(slide, desc, emu(1.0), y + emu(0.45), emu(10), emu(0.8), font_size=14, color=GRAY)
    y += emu(1.5)

# Tip box
add_body_text(slide, "Tip: Supported formats are .jpg, .png, .bmp  |  Subfolders (Good, Reject_Epoxy, etc.) are loaded automatically for training", emu(1.0), emu(5.8), emu(10), emu(0.5), font_size=13, color=GREEN)

# =============================================
# Slide 4: Set ROI (Die & Wall)
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Set ROI: Die & Wall Calibration", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Die ROI
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Die ROI", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=ACCENT)
die_text = """1. Click [Set Die ROI] or press F2
2. A large popup window appears
3. Click and drag to draw a rectangle around the die
4. Click [Accept] to confirm (or [Redraw] to try again)
5. Die position is used as the starting point for epoxy measurement

Note: Die detection uses template matching with +/-5px
constraint to keep position stable across images."""
add_body_text(slide, die_text, emu(0.8), emu(2.5), emu(5.3), emu(4), font_size=13, color=WHITE)

# Wall ROI
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Wall ROI", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=ACCENT)
wall_text = """1. Click [Set Wall ROI] or press F3
2. A large popup window appears
3. Draw a rectangle at the inner lead tip positions
4. Click [Accept] to confirm

Important: Wall = inner edge of the lead tips
- Epoxy gap is measured FROM die edge TO wall
- Accurate wall position is critical for detection
- Use Point Picker to find exact lead tip coordinates"""
add_body_text(slide, wall_text, emu(7.1), emu(2.5), emu(5.3), emu(4), font_size=13, color=WHITE)

# =============================================
# Slide 5: Run Detection
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Run Detection (F5)", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

add_panel(slide, emu(0.5), emu(1.5), emu(12.3), emu(5.3))

detect_text = """Press F5 or click [Detect All] to run analysis on the current image.

The display shows two analysis results side by side:

   Traditional CV (Left Canvas)                    Hybrid RF (Right Canvas)
   - Yellow box = Wall ROI                          - Classification by Random Forest
   - Orange box = Die ROI                           - Uses extracted features from image
   - Red tint = Epoxy region                        - Requires trained model
   - Gap measurements per side (in pixels)          - Shows confidence percentage

Results Panel (Bottom):
   - Approach Comparison: shows each approach's verdict
   - Epoxy Gap Measurement: detailed per-side gap values
   - Statistics Chart: Good/Reject distribution pie chart

Decision Mode:
   Majority vote combines both approaches.
   Tie-breaking: Reject wins (strict mode).
   Severity order: Reject_Epoxy > Reject_SealVoid > Reject_Marginal"""

add_body_text(slide, detect_text, emu(0.8), emu(1.8), emu(11), emu(5), font_size=14, color=WHITE)

# =============================================
# Slide 6: Auto Run
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Auto Run (F8)", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Left - Steps
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "How to Use", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

auto_steps = """1. Press F8 or click [Auto Run]
2. Enter LOT ID (e.g., LOT-2024-001)
3. Adjust parameters if needed:
   - ep_gap_good: Good threshold (default 7)
   - ep_gap_marginal: Marginal threshold (default 3)
   - seal_void_thresh: Void threshold (default 142)
   - bright_thresh: Brightness threshold (default 215)
4. Click [Start] to begin processing
5. Progress bar shows completion status
6. Click [Stop] to pause (can Resume later)"""
add_body_text(slide, auto_steps, emu(0.8), emu(2.5), emu(5.3), emu(4), font_size=13, color=WHITE)

# Right - Features
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Features", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

auto_features = """Folder Sorting:
  Images are automatically sorted into:
  - Good/
  - Reject_Epoxy/
  - Reject_Marginal/
  - Reject_SealVoid/

CSV Export:
  Results exported to CSV with:
  - Filename, Classification, Confidence
  - Per-approach results
  - LOT ID and timestamp

Resume:
  If stopped, click [Resume] to continue
  from where you left off."""
add_body_text(slide, auto_features, emu(7.1), emu(2.5), emu(5.3), emu(4), font_size=13, color=GREEN)

# =============================================
# Slide 7: Parameters
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Detection Parameters", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

add_panel(slide, emu(0.5), emu(1.5), emu(12.3), emu(5.3))

params = [
    ("Parameter", "Default", "Description", ACCENT),
    ("ep_gap_good", "7", "Minimum epoxy gap (px) to classify as Good", WHITE),
    ("ep_gap_marginal", "3", "Minimum gap (px) to classify as Marginal (below = Reject_Epoxy)", WHITE),
    ("seal_void_thresh", "142", "Ring zone mean intensity threshold for void detection", WHITE),
    ("bright_thresh", "215", "Brightness threshold for epoxy front detection in scan lines", WHITE),
    ("n_scan_lines", "7", "Number of parallel scan lines per side for gap measurement", WHITE),
    ("scan_width", "5", "Width of each scan strip (pixels)", WHITE),
    ("die_skip_px", "10", "Pixels to skip from die edge before starting scan", WHITE),
]

y = emu(2.0)
for i, (name, default, desc, color) in enumerate(params):
    fs = 14 if i == 0 else 13
    bold_color = ACCENT if i == 0 else GREEN
    add_body_text(slide, name, emu(0.8), y, emu(3), emu(0.4), font_size=fs, color=bold_color)
    add_body_text(slide, default, emu(4.0), y, emu(1.5), emu(0.4), font_size=fs, color=ORANGE if i > 0 else ACCENT)
    add_body_text(slide, desc, emu(5.5), y, emu(7), emu(0.4), font_size=fs, color=color)
    y += emu(0.55)

add_body_text(slide, "Tip: Use [Reset] in Auto Run dialog to restore all parameters to defaults", emu(0.8), emu(6.0), emu(10), emu(0.5), font_size=13, color=GRAY)

# =============================================
# Slide 8: AI Learning
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "AI Learning & Retraining", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Left - How to retrain
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "How to Retrain", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

train_text = """1. Go to AI Learning menu > Retrain Model
2. Click [Load Folder] to select training data
   - Folder must contain subfolders:
     Good/, Reject_Epoxy/, Reject_Marginal/,
     Reject_SealVoid/
3. Select features to use (checkboxes)
4. Click [Start Training]
5. Progress shows 4 stages:
   - Feature extraction
   - Feature selection
   - Model training
   - Model evaluation
6. New model is automatically loaded"""
add_body_text(slide, train_text, emu(0.8), emu(2.5), emu(5.3), emu(4), font_size=13, color=WHITE)

# Right - Feature groups
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Feature Groups", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

features_text = """Epoxy Gap Features:
  Gap measurements from 7 scan lines per side
  (Top, Bottom, Left, Right)

Brightness Features:
  Epoxy region brightness statistics
  (Mean, Std, Min, Max per side)

Void Features:
  Ring zone intensity analysis
  (Inner ring, Outer ring mean values)

Texture Features:
  GLCM-based texture descriptors
  (Contrast, Homogeneity, Energy, Correlation)

Tip: Use Auto Run sorted folders as training data.
The sorted results provide labeled images for retraining."""
add_body_text(slide, features_text, emu(7.1), emu(2.5), emu(5.3), emu(4), font_size=13, color=GREEN)

# =============================================
# Slide 9: Export & Results
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Export & Results", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

add_panel(slide, emu(0.5), emu(1.5), emu(12.3), emu(5.3))

export_text = """CSV Export (from Auto Run):
  - Automatically generated after Auto Run completes
  - Saved in the source folder as: results_<LOT_ID>_<timestamp>.csv
  - Contains: Filename, Classification, Confidence, Traditional CV result, Hybrid RF result

Folder Sorting:
  - Images are copied (not moved) to classification subfolders
  - Original images remain untouched
  - Subfolders: Good/, Reject_Epoxy/, Reject_Marginal/, Reject_SealVoid/

Statistics Chart:
  - Pie chart showing distribution of classifications
  - Updated in real-time during Auto Run
  - Also available after single image detection (F5)

AI Vision Map:
  - Shows which image regions the AI model focuses on
  - Heatmap overlay with JET colormap (blue=low, red=high focus)
  - Feature importance bar chart
  - Available after Hybrid RF analysis"""

add_body_text(slide, export_text, emu(0.8), emu(1.8), emu(11), emu(5), font_size=14, color=WHITE)

# =============================================
# Slide 10: Keyboard Shortcuts
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Keyboard Shortcuts", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Left column
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "File & Navigation", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

shortcuts_left = [
    ("F1", "Open Folder"),
    ("Left / Right", "Previous / Next Image"),
    ("Mouse Wheel", "Zoom In / Out"),
    ("Click + Drag", "Pan Image"),
    ("Escape", "Close Popup / Cancel"),
]
y = emu(2.5)
for key, desc in shortcuts_left:
    add_body_text(slide, key, emu(0.8), y, emu(2.5), emu(0.4), font_size=15, color=ACCENT)
    add_body_text(slide, desc, emu(3.0), y, emu(3), emu(0.4), font_size=15, color=WHITE)
    y += emu(0.55)

# Right column
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Analysis & Tools", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=WHITE)

shortcuts_right = [
    ("F2", "Set Die ROI"),
    ("F3", "Set Wall ROI"),
    ("F5", "Detect All (Run Analysis)"),
    ("F8", "Auto Run"),
    ("F9", "Export Results"),
]
y = emu(2.5)
for key, desc in shortcuts_right:
    add_body_text(slide, key, emu(7.3), y, emu(2.5), emu(0.4), font_size=15, color=ACCENT)
    add_body_text(slide, desc, emu(9.3), y, emu(3), emu(0.4), font_size=15, color=WHITE)
    y += emu(0.55)

# =============================================
# Slide 11: Tips & Troubleshooting
# =============================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide)

add_title_text(slide, "Tips & Troubleshooting", emu(0.8), emu(0.4), emu(11), emu(0.8), font_size=36)

# Tips
add_panel(slide, emu(0.5), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Best Practices", emu(0.8), emu(1.7), emu(5), emu(0.6), font_size=22, color=GREEN)

tips = """- Always set Die and Wall ROI before detection
- Use Point Picker to find exact lead positions
- Run Auto Run on a sample batch first
- Check sorted folders for misclassifications
- Use misclassified images as training data
- Keep LOT ID consistent for traceability
- Export CSV before closing the application
- Retrain AI model after significant corrections"""
add_body_text(slide, tips, emu(0.8), emu(2.5), emu(5.3), emu(4), font_size=14, color=WHITE)

# Troubleshooting
add_panel(slide, emu(6.8), emu(1.5), emu(5.8), emu(5.3))
add_title_text(slide, "Troubleshooting", emu(7.1), emu(1.7), emu(5), emu(0.6), font_size=22, color=RED)

trouble = """100% Reject rate:
  - Check Wall ROI position (too close to die?)
  - Increase ep_gap_good threshold

Low detection accuracy:
  - Verify Die ROI covers the actual die
  - Check bright_thresh matches image quality
  - Retrain Hybrid RF with more samples

Hybrid RF shows "No Model":
  - Go to AI Learning > Retrain Model
  - Load labeled data and train

Auto Run stops unexpectedly:
  - Check console for error messages
  - Verify all images are valid formats
  - Try with smaller batch first"""
add_body_text(slide, trouble, emu(7.1), emu(2.5), emu(5.3), emu(4), font_size=13, color=WHITE)

# Save
output_path = r"D:\python\X-ray\XRay_Inspection_UserGuide.pptx"
prs.save(output_path)
print(f"Saved: {output_path}")
