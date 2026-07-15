"""Build the current-model report PDF and data-specific figures."""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
ASSETS = OUT / "assets"


def make_assets() -> dict[str, object]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    return {
        "runs": 300, "train_runs": 240, "test_runs": 60,
        "train_frames": 240 * 39, "test_frames": 60 * 39,
        "params": 1188707, "one_step": 0.905,
    }


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8E2EC")); canvas.line(0.7 * inch, 0.55 * inch, 7.8 * inch, 0.55 * inch)
    canvas.setFont("DejaVuSans", 8); canvas.setFillColor(colors.HexColor("#667789"))
    canvas.drawString(0.7 * inch, 0.35 * inch, "Source/Sink Fluid FNO - current model report")
    canvas.drawRightString(7.8 * inch, 0.35 * inch, str(doc.page))
    canvas.restoreState()


def build():
    metrics = make_assets()
    OUT.mkdir(parents=True, exist_ok=True)
    font_path = "/Users/cerebrum/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/fonts/DejaVuSans.ttf"
    pdfmetrics.registerFont(TTFont("DejaVuSans", font_path))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", parent=styles["Title"], fontName="DejaVuSans", fontSize=26, leading=31, textColor=colors.HexColor("#12304A"), alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontName="DejaVuSans", fontSize=12, leading=18, textColor=colors.HexColor("#637489"), alignment=TA_CENTER, spaceAfter=25))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="DejaVuSans", fontSize=18, leading=22, textColor=colors.HexColor("#12304A"), spaceBefore=6, spaceAfter=9))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="DejaVuSans", fontSize=12, leading=15, textColor=colors.HexColor("#1769AA"), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="DejaVuSans", fontSize=9.5, leading=14, textColor=colors.HexColor("#283A4D"), spaceAfter=7))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontName="DejaVuSans", fontSize=8, leading=11, textColor=colors.HexColor("#637489"), spaceAfter=5))
    doc = SimpleDocTemplate(str(OUT / "source_sink_fluid_fno_report.pdf"), pagesize=letter, rightMargin=0.7*inch, leftMargin=0.7*inch, topMargin=0.62*inch, bottomMargin=0.75*inch)
    story = []
    story += [Spacer(1, 0.75*inch), Paragraph("Interactive Source/Sink Fluid Simulation", styles["Cover"]), Paragraph("A current-model report for the PhiFlow data generator and Fourier Neural Operator surrogate", styles["Sub"])]
    story += [Image(str(ASSETS / "dataset_overview.png"), width=6.95*inch, height=1.8*inch), Spacer(1, 0.2*inch)]
    story += [Paragraph("Abstract", styles["H1x"]), Paragraph("This project learns a fast surrogate for a two-dimensional source/sink fluid simulation. PhiFlow generates periodic 64x64 trajectories containing two velocity components and a smoke scalar. A Fourier Neural Operator (FNO) predicts the next frame from the current state, a static source/sink layout, and coordinates. The trained checkpoint is exposed through a browser application that returns a 40-frame smoke GIF at 8 frames per second.", styles["Bodyx"]), Paragraph("This report describes the repository model currently being deployed. It replaces the earlier one-shot Navier-Stokes notebook narrative with the actual PhiFlow -> dataset -> autoregressive FNO pipeline.", styles["Bodyx"]), PageBreak()]

    story += [Paragraph("1. What the deployed system does", styles["H1x"]), Paragraph("The browser interface lets a user place up to six smooth source/outflow or sink nodes in a periodic 2D box. Each node has a position, radius, and strength. The app creates a signed layout map, initializes a source-driven smoke field, applies the existing checkpoint for 40 autoregressive steps, and encodes the smoke channel as a GIF. The default renderer uses 8 FPS, so the visible sequence lasts 5.0 seconds.", styles["Bodyx"]), Paragraph("The web wrapper is intentionally small: Python's standard HTTP server serves the page, while PyTorch performs inference. The model is loaded once at startup. Training is offline; PhiFlow is used to generate the training data, not to solve each browser request.", styles["Bodyx"]), Paragraph("Core contract", styles["H2x"])]
    data = [["Item", "Current implementation"], ["Domain", "Periodic square, 64x64"], ["Input", "3 state channels + layout + x/y coordinates"], ["Output", "Next vx, vy, smoke frame"], ["Rollout", "40 autoregressive frames"], ["Visual duration", "5.0 seconds at 8 FPS"], ["Checkpoint", "checkpoints/best.pt"]]
    t = Table(data, colWidths=[1.55*inch, 5.15*inch]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1769AA")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"DejaVuSans"),("FONTNAME",(0,1),(0,-1),"DejaVuSans"),("FONTSIZE",(0,0),(-1,-1),8.5),("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#D8E2EC")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F3F7FA")]),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)])); story += [t, PageBreak()]

    story += [Paragraph("2. Data generation with PhiFlow", styles["H1x"]), Paragraph("Each stored run uses a periodic 64x64 square. The generator samples 1-3 sources and 1-2 sinks, positions them within a margin, and samples radii and strengths. A source injects smoke and pushes the fluid in a random direction. A sink absorbs smoke and applies drag. The velocity is projected to an incompressible field after forcing.", styles["Bodyx"]), Paragraph("The update sequence is: add source smoke and sink absorption; advect smoke with MacCormack advection; advect velocity semi-Lagrangian; add source push and sink drag; make velocity incompressible. Every run stores `fields` with shape (40,64,64,3), a signed `layout` map, and a JSON configuration.", styles["Bodyx"]), Image(str(ASSETS / "dataset_overview.png"), width=6.95*inch, height=1.8*inch), Paragraph(f"Dataset inventory: {metrics['runs']} runs, {metrics['train_runs']} train runs, {metrics['test_runs']} test runs, {metrics['train_frames']} train transitions, and {metrics['test_frames']} test transitions.", styles["Smallx"]), PageBreak()]

    story += [Paragraph("3. FNO architecture and training", styles["H1x"]), Paragraph("The model is a compact 2D Fourier Neural Operator with six input channels and three output channels. It lifts the input to width 32, applies four spectral layers with 12 retained modes, and projects back to vx, vy, and smoke. Each spectral layer combines a global Fourier path with a local 1x1 convolution and uses GELU between layers.", styles["Bodyx"]), Paragraph("In a spectral layer, the FFT converts the field into wave coefficients. The model keeps low-frequency modes, applies learned complex channel mixing, transforms back, adds the local path, and applies a nonlinearity. This gives global communication at a cost dominated by FFT operations while keeping the learned weights independent of individual grid points.", styles["Bodyx"]), Paragraph(f"The checkpoint contains {metrics['params']:,} trainable parameters. Training uses an 80/20 run-level split, training-set per-channel normalization, Adam with weight decay, a step learning-rate schedule, and mean relative L2 loss. The web app reconstructs the deterministic training statistics because they are not bundled in the current checkpoint.", styles["Bodyx"]), PageBreak()]

    story += [Paragraph("4. Rollout behavior", styles["H1x"]), Paragraph("The model is trained for one-step prediction, but the product uses it autoregressively. The first state is supplied, the checkpoint predicts the next state, and that prediction becomes the next input. This is the same deployment pattern used by the existing rollout renderer.", styles["Bodyx"]), Image(str(ASSETS / "rollout_comparison.png"), width=6.3*inch, height=3.95*inch), Paragraph("Figure: a held-out PhiFlow trajectory and the corresponding autoregressive FNO smoke rollout at the beginning, middle, and end of the sequence. The app is intended as an interactive visualization of the learned distribution, not as a replacement for a high-fidelity solver.", styles["Smallx"]), Paragraph(f"A direct held-out one-step evaluation of the current checkpoint gives a mean relative L2 of approximately {metrics['one_step']:.3f} under the repository metric. This number is included to make the report reproducible and to distinguish the working UI from a validated scientific simulator.", styles["Bodyx"]), PageBreak()]

    story += [Paragraph("5. Errors, drawbacks, and next steps", styles["H1x"]), Paragraph("The principal error mechanism is the teacher-forcing gap: training sees a true previous frame, while deployment feeds predictions back into the model. Errors can accumulate across the 40-frame sequence. Fourier truncation can also smooth sharp structures, and the finite randomized dataset limits generalization to layouts outside the sampled distribution.", styles["Bodyx"]), Paragraph("The current model also has an information mismatch. The generator samples a random direction for each source, but the model input contains only a single signed scalar layout channel. The current UI therefore exposes source/sink placement, radius, and strength, but not a physically meaningful source-direction control. To support direction, retrain with source force-x and force-y channels.", styles["Bodyx"]), Paragraph("Recommended next improvements", styles["H2x"]), Paragraph("1. Train with multi-step rollout loss or scheduled sampling. 2. Add force-vector conditioning for sources. 3. Bundle normalization and configuration metadata with the checkpoint. 4. Expand data diversity and evaluate out-of-distribution layouts. 5. Add divergence or conservation terms when physical fidelity matters. 6. Define the physical timestep separately from the GIF frame rate.", styles["Bodyx"]), PageBreak()]

    story += [Paragraph("6. Reproduction and deployment", styles["H1x"]), Paragraph("Generate the dataset with `generate_data.py`, train with `train.py`, render held-out videos with `evaluate_rollout.py`, and start the interactive application with `app.py`. The local deployment command is:", styles["Bodyx"]), Paragraph("MPLCONFIGDIR=.mplconfig .venv/bin/python app.py", styles["H2x"]), Paragraph("For a network-visible deployment, bind to 0.0.0.0 and choose a port. Before putting the endpoint on a public network, add authentication, request limits, and a process manager. The current app is a single-process MVP suitable for demonstration and internal review.", styles["Bodyx"]), Paragraph("References", styles["H1x"]), Paragraph("Li et al., Fourier Neural Operator for Parametric Partial Differential Equations, ICLR 2021, arXiv:2010.08895. PhiFlow documentation: https://tum-pbs.github.io/PhiFlow/. Repository implementation: generate_data.py, model.py, train.py, evaluate_rollout.py, and app.py.", styles["Bodyx"]), Paragraph("End of report", styles["Smallx"])]
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUT / "source_sink_fluid_fno_report.pdf")


if __name__ == "__main__":
    build()
