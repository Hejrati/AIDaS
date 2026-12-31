"""Workflow tutorial text and step mapping, independent of the dialog layout."""

from __future__ import annotations

from dataclasses import dataclass

from aidas.ui.workflow_labels import E2E_TAB_NAME, SDB_TAB_NAME


StagePointGroups = tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]


@dataclass(frozen=True)
class TutorialPage:
    """One independently navigable page in the workflow tutorial."""

    key: str
    navigation_label: str
    title: str
    purpose: str
    input_summary: str
    function_summary: str
    output_summary: str
    completion_check: str
    stage_points: StagePointGroups = ((), (), ())
    tips: tuple[str, ...] = ()
    step_index: int | None = None

    @property
    def summaries(self) -> tuple[str, str, str]:
        """Return the input, operation and output in display order."""
        return self.input_summary, self.function_summary, self.output_summary


TUTORIAL_PAGES: tuple[TutorialPage, ...] = (
    TutorialPage(
        key="overview",
        navigation_label="Workflow overview",
        title="From raw OCT scans to ISez measurements",
        purpose=(
            f"Start with Step 0, {E2E_TAB_NAME}, if you have a Heidelberg .e2e file. "
            f"If you already have .sdb files, go straight to Step 1, {SDB_TAB_NAME}."
        ),
        input_summary="A Heidelberg .e2e archive or folders containing .sdb OCT scans",
        function_summary="Crop, segment, flatten, analyze, then compile measurements",
        output_summary="Analyze images, diagnostics, ROI stacks, and one compiled Excel workbook",
        completion_check=(
            "The workflow is complete when Step 5 has combined the selected Step 3 "
            "and Step 4 measurements into rrMCPAR_ELMRPE_ONL.xlsx."
        ),
        tips=(
            "Choose a topic on the left, then use Open Step to go to that workspace.",
            "Use the green button at the end of a step to open its results in the next workspace.",
            "To resume later, open the relevant step and select the folder containing your saved work.",
        ),
    ),
    TutorialPage(
        key="step0",
        navigation_label=f"Step 0 - {E2E_TAB_NAME}",
        title=f"Step 0 - {E2E_TAB_NAME} (optional)",
        purpose=(
            "Preview a Heidelberg E2E archive and save one OCT scan as an SDB for cropping. "
            "If you already have an .sdb file, start at Step 1."
        ),
        input_summary="Choose a folder and select a Heidelberg .e2e file",
        function_summary="Review the images and select one OCT scan",
        output_summary="Save a verified .sdb file and open it in Step 1",
        completion_check=(
            "The status bar shows Saved and verified with your filename, "
            "and Go to Step 1 turns green."
        ),
        stage_points=(
            (
                "Click the green folder button and choose the folder containing your .e2e files.",
                "The first file opens automatically. Click a filename in the upper list to see its series and scans in the lower list.",
                "Expand a Series ID and click a scan to preview it. The Scans column shows the number of scans in each series.",
                "Use the arrows above the image to move one scan at a time, or drag the slider to browse the series.",
            ),
            (
                "Use Infrared + OCT to see both images together. Select OCT or Infrared to inspect either image on its own.",
                "Release the slider on the scan you want. Check the series ID and scan number below the image before converting.",
            ),
            (
                "Click Convert to SDB… and choose a folder and a new .sdb filename.",
                "Wait for Saved and verified in the status bar. AIDaS checks the saved file and disables Convert to SDB for this scan.",
                f"Click Go to Step 1 to open the saved scan in {SDB_TAB_NAME}.",
            ),
        ),
        tips=(
            f"If you open an existing .sdb through File → Open E2E or SDB..., choose 1 {SDB_TAB_NAME} in the prompt to skip conversion.",
            "If Local copy required appears, copy the file or folder to a local disk outside cloud sync and choose the local copy.",
            "Preview only means a required infrared or auxiliary image is missing or ambiguous. Select another scan or series.",
            "Use Refresh to find new files in the folder. To export another scan, select it and choose a new filename.",
        ),
        step_index=-1,
    ),
    TutorialPage(
        key="step1",
        navigation_label=f"Step 1 - {SDB_TAB_NAME}",
        title=f"Step 1 - {SDB_TAB_NAME}",
        purpose=(
            "Step 1 decodes raw SDB data, lets you isolate the retinal region, and "
            "normalizes the crop into the Analyze image used by segmentation."
        ),
        input_summary="A parent folder with one or more nested .sdb image folders",
        function_summary="Decode raw pixels, select an ROI, and scale the crop",
        output_summary="One folder-level two-slice 16-bit light.hdr and light.img pair",
        completion_check=(
            "Each folder you want to segment contains both light.hdr and light.img, "
            "and its queue row is shown as completed."
        ),
        stage_points=(
            (
                "Select the parent directory; AIDaS discovers its nested .sdb image folders.",
                "Choose a discovered folder and image. The first image previews automatically; enable Exclude saved cropped folders to show only unfinished work.",
                "Verify Width, Height, Offset, and Little-endian. Height, Offset, and byte order reread the source; Width crops or pads the preview and becomes the decode width for the next image.",
                "Define the ROI by dragging on the image or entering X, Y, Width, and Height; the crop menu offers Auto OCT Region and Whole Image.",
            ),
            (
                "Choose Crop & Scale to create the Target view. AIDaS repeats the crop three times horizontally and once vertically; Undo returns to the editable Source view.",
                "Choose Save to write or replace the current result, mark the queue row complete, and open the next SDB image automatically.",
            ),
            (
                "Each processed folder receives a two-slice, 16-bit light.hdr and light.img Analyze pair.",
                "Completed queue rows identify the folders that are ready for segmentation.",
                "Go to Step 2 opens those completed folders in a preloaded review; confirm the selected rows and choose Run.",
            ),
        ),
        tips=(
            "If the preview looks shifted or noisy, recheck the byte offset, dimensions, and byte order before cropping.",
            "Save is enabled only after Crop & Scale has produced a target image.",
        ),
        step_index=0,
    ),
    TutorialPage(
        key="step2",
        navigation_label="Step 2 - Segment",
        title="Step 2 - Segment retinal boundaries",
        purpose=(
            "Step 2 identifies the six retinal layer boundaries and foveal center "
            "required by flattening. AI generates the boundary traces for review. "
            "Boundary editing is disabled by default; the foveal center remains adjustable."
        ),
        input_summary="Step 1 Light Analyze pairs, loaded from selected folders",
        function_summary="Confirm the fovea, identify the image as temporal or nasal, and review six boundaries",
        output_summary="Nasal and temporal folders containing 16-bit Light and 8-bit Light_MARKED pairs",
        completion_check=(
            "All six boundaries and the foveal line have been reviewed, the image side "
            "is correct, and each nasal/temporal folder contains Light and Light_MARKED Analyze pairs."
        ),
        stage_points=(
            (
                "Use the Step 1 handoff or Select folders to segment, then review the discovered Light images and choose the ready rows.",
                "Folders that already contain Light_MARKED are identified and skipped.",
                "For each image, drag the foveal marker to the center, then choose Set Fovea.",
                "Next identify the image as Temporal or Nasal. Both prompts are required; Exit cancels the batch.",
            ),
            (
                "Use the boundary legend to match each layer to its color on the image. Boundary lines are locked by default; the foveal marker can still be adjusted.",
                "For ImageJ-style editing, turn on Enable manual segmentation (Step 2) in Settings > Step 2: Segmentation. Select an incomplete boundary to draw; double-click to finish. Select a completed boundary to edit its handles. The arrow buttons revert or regenerate lines.",
            ),
            (
                "Save or Save all commits the reviewed results; unsaved AI results and edits exist only in the open review tabs.",
                "AIDaS creates nasal and temporal child folders with normalized two-slice, 2133-pixel-wide 16-bit Light and 8-bit Light_MARKED pairs, mirrored according to the selected image side.",
                "Go to Step 3 preflights, saves, and hands the completed nasal and temporal folders to the R batch review.",
            ),
        ),
        tips=(
            "The lists track RNFL-Vitreous, GCL-RNFL, INL-IPL, ONL-OPL, ELM, and RPE.",
            "Step 2 normalizes saved images to two slices and 2133 pixels wide so Step 3 receives consistent geometry.",
        ),
        step_index=1,
    ),
    TutorialPage(
        key="step3",
        navigation_label="Step 3 - Flatten",
        title="Step 3 - Flatten the retina with the R workflow",
        purpose=(
            "Step 3 uses the fovea and boundary markers to sample perpendicular to "
            "the RPE, align retinal profiles, flatten the volume, and create the layer-analysis outputs."
        ),
        input_summary="Matching 16-bit Light and 8-bit Light_MARKED Analyze pairs",
        function_summary="Run the main and output R scripts, monitor progress, and review diagnostics",
        output_summary="_flat_LIGHT.hdr/_flat_LIGHT.img, R workspaces, plots, profiles, and logs",
        completion_check=(
            "A successful R batch result preserves _thickness_vs_distance_from_fovea_LIGHT.txt "
            "and saves its cleaned measurements in _thickness_vs_distance_from_fovea_LIGHT2.xlsx. "
            "The previews should show a plausible "
            "foveal vertex and tissue borders; every folder handed to Step 4 must also contain a "
            "complete _flat_LIGHT Analyze pair."
        ),
        stage_points=(
            (
                "If required, run Set up R and packages; the workflow requires R 3.3.1 with the bundled AnalyzeFMRI and RNiftyReg dependencies.",
                "Use the Step 2 handoff or Select folders to flatten.",
                "AIDaS verifies matching readable 16-bit Light and 8-bit Light_MARKED pairs with identical slice, height, and width dimensions; folders with existing RData are locked and skipped.",
                "Select ready folders, set Batch size, and choose Parallel or Sequential execution. R scripts run without an automatic timeout, and the core limit is shared with active Step 2 CPU work.",
            ),
            (
                "Run selected folders and follow each folder’s progress and log. Stop terminates active R process trees and cancels queued folders; failed and cancelled folders remain identified.",
                "Review temporal and nasal vertex and tissue-border images together in the results grid; click any image for a zoomed view, or use Load R results to reopen a completed folder.",
            ),
            (
                "Each valid result contains a complete _flat_LIGHT.hdr and _flat_LIGHT.img Analyze pair.",
                "The run also produces LIGHT R workspaces, diagnostic plots, profiles, logs, the original _thickness_vs_distance_from_fovea_LIGHT.txt, and the cleaned _thickness_vs_distance_from_fovea_LIGHT2.xlsx.",
                "Go to Step 4 becomes available for valid flattened folders and transfers them to ROI analysis.",
            ),
        ),
        tips=(
            "The fovea marker value is 243 and the RPE marker value is 255; the technical diagram shown in the idle Step 3 workspace explains minimum marker coverage and depth geometry.",
            "The selected R-script versions are managed in Settings; the Process panel starts setup, scanning, and result loading.",
            "Optimized deeper layers is the default for both the main and output scripts. It preserves RPE, OLM, ONL/OPL, INL/IPL, and foveal calculations; the surface boundary remains an internal reference while GCL/RNFL processing is skipped. Select Original script or Optimized version in Settings to retain all six boundaries.",
            "Deeper-layer outputs retain all 90 depth positions and eight thickness columns. Omitted superficial results are NA; zero-filled regions in normalized Analyze images are display placeholders, not measured brightness. Step 5's ELM-RPE columns remain available.",
        ),
        step_index=2,
    ),
    TutorialPage(
        key="step4",
        navigation_label="Step 4 - MCP/AR",
        title="Step 4 - MCP/AR profile measurements",
        purpose=(
            "Step 4 measures the inner-segment ellipsoid zone across 20 peripheral "
            "ROIs and one foveal ROI, then reproduces the lab's MATLAB/ImageJ-style outputs."
        ),
        input_summary="Completed Step 3 _flat_LIGHT Analyze pairs, using slice 0",
        function_summary="Automatically detect or manually revise profile bounds for 21 ROIs and calculate shape measurements",
        output_summary="ROI_to_move_stck.tif with measurements, MAX_Stack.tif, and rr_MCPAR.xlsx in each processed folder",
        completion_check=(
            "Every selected folder has finished saving and contains "
            "ROI_to_move_stck.tif with its measurement record and MAX_Stack.tif. "
            "New builds also save rr_MCPAR.xlsx in each processed folder, including nasal and temporal."
        ),
        stage_points=(
            (
                "Use the Step 3 handoff or Select folders for ROI; the scanner selects complete _flat_LIGHT pairs and locks folders whose final outputs already exist.",
                "Open a folder tab; Step 4 analyzes slice 0 of the flattened stack.",
                "Select one of 21 ROIs from the table or overview grid: 20 peripheral 120-column bands plus the foveal ROI.",
                "Use Auto-detect ROIs 1-20 to propose Start positions in 70-90 and End positions in 90-110. ROI 21 has a different shape and always requires manual Start and End selection. Plot clicks snap within a fixed ±6-sample window by default. Check Disable automatic line positioning between the grid and bottom plot to keep the lines where you place them.",
            ),
            (
                "For ROIs 1-20, automatic detection smooths each profile with a degree-2 Savitzky-Golay filter, finds two minima around an internal maximum, validates peak prominence and quadratic fit, and checks agreement across those ROIs. High-confidence results are accepted. ROI 21 and uncertain plots are marked Needs review. A shaded review tile can show an estimate, including a suitable End point up to six samples beyond the configured range. Double-click the tile to confirm or adjust the estimate. Tiles without a reliable estimate stay blank.",
                "When automatic detection confirms a peripheral ROI, the enlarged MCP/AR editor opens automatically at ROI 1. Double-click a tile marked Needs review to open it directly. Check the suggested Start and End lines and adjust them if needed. For ROI 21 and other plots without suggestions, select both points on the profile. Confirm and Next saves the selection and opens the next numbered ROI. Confirm and Close saves the final plot and closes the editor.",
            ),
            (
                "When every ROI in the current file is confirmed or excluded, Step 4 opens the next file that still needs review. It opens the matching temporal image first when available. When the last file is temporal and its foveola is confirmed, Build Stack starts automatically. You can also start the build manually. Confirm or exclude every plot marked for review to enable Build Stack.",
                "The build saves ROI_to_move_stck.tif with its measurements, MAX_Stack.tif, and rr_MCPAR.xlsx in each processed folder. The workbook keeps each ROI in its original position and leaves excluded measurements blank. After saving, Go to next tab becomes available while folders remain. Go to Step 5 becomes available when all are complete. Select Restart this file for one open file or Restart plots to choose which files to restart.",
                "After all stacks finish saving, Step 5 opens with the measurement root, output path, and folder tree prepared, then creates the final Excel workbook automatically after checking the folders. No extra confirmation is needed. Go to Step 5 also transfers the measurement folders.",
            ),
        ),
        tips=(
            "Every ROI starts included. Use Exclude in the ROI table or enlarged editor, or uncheck the tile's box, to leave its rrMCP/AR Excel cell blank. Use Include or check the tile again to restore its previous edits.",
            "Double-click a plot to inspect its profile and available Major, Minor, Angle, Circ., AR, rrMCP/AR, and Solidity measurements. Use Previous and Next or the Left and Right arrow keys to browse all ROIs, including those that need review. Zoomed manual edits use the exact samples you select.",
            "Use Apply changes to save corrections in a confirmed plot. Edits in the bottom profile can also confirm an ROI. Manual corrections are protected from late automatic detection results.",
            "The folder scanner also accepts legacy Results.xlsx or Results_org.xlsx as the measurement workbook when deciding that earlier work is complete.",
        ),
        step_index=3,
    ),
    TutorialPage(
        key="step5",
        navigation_label="Step 5 - Create Excel File",
        title="Step 5 - Create Excel File",
        purpose=(
            "Step 5 combines measurements produced throughout the workflow into "
            "one Excel file for downstream review and analysis."
        ),
        input_summary="A group / subject / nasal or temporal folder tree containing Step 3 thickness tables and Step 4 ROI stacks",
        function_summary="Combine rrMCP/AR and ELM-RPE measurements into an Excel file",
        output_summary="rrMCPAR_ELMRPE_ONL.xlsx",
        completion_check=(
            "A completion message confirms the Excel file was saved, and the "
            "selected output path contains the compiled workbook (rrMCPAR_ELMRPE_ONL.xlsx by default)."
        ),
        stage_points=(
            (
                "When all selected Step 4 stacks have finished saving, the handoff prepares the measurement folders, output path, and folder tree and starts compilation automatically after the folder scan. Each completed stack build triggers one export. Opening this workspace or browsing to another folder alone does not create an Excel file.",
                "Review the Excel file path and choose a different .xlsx destination if needed.",
                "Choose whether to include the fovea RPEtoOLM row in the ELM-RPE sheet.",
                "Use Create Excel File to rerun compilation after changing the paths or options, or to compile an existing folder of measurements selected through Browse.",
            ),
            (
                "AIDaS reads current measurements from ROI_to_move_stck.tif and accepts compatible legacy workbooks, then reads the Step 3 ELM-RPE exports from cleaned LIGHT2 Excel tables. Original LIGHT text exports stay unchanged. The nasal/temporal parent folder supplies the full subject ID. Its parent folder supplies the group name, including custom names or LE and RE. Folders without Step 4 measurements are ignored.",
                "Explore the Folder contents canvas to see recorded Step 4 results. Hide other files is checked by default; uncheck it to also see thickness tables, fovea measurements, and other image stacks. Expand or collapse folders and use Refresh to read changes. Files outside nasal/temporal folders are visible with an explanation. Inputs stay locked while the Excel file is being created.",
            ),
            (
                "AIDaS creates the rrMCP-AR, ELM-RPE, and Extraction_log worksheets.",
                "The Excel file is saved at the selected output path.",
                "A completion message confirms that the workbook is ready. The saved workbook appears in the folder tree when it is inside the selected directory.",
            ),
        ),
        tips=(
            "Select a common parent to include every group. Each group gets ID, Row, Nasal, and Temporal columns on each measurement sheet. Row numbers restart at 1 for each subject. rrMCP-AR retains every saved ROI, including the fovea ROI; the fovea checkbox controls only the additional ELM-RPE thickness row.",
            "AIDaS reads measurements stored with current ROI stacks and continues to accept recognized legacy workbooks.",
        ),
        step_index=4,
    ),
)


def tutorial_page_index_for_step(step_index: int) -> int:
    """Map the app's workflow index (-1 for pre-analysis) to a tutorial page."""

    try:
        step_index = int(step_index)
    except (TypeError, ValueError):
        return 0
    for page_index, page in enumerate(TUTORIAL_PAGES):
        if page.step_index == step_index:
            return page_index
    return 0


OVERVIEW_CARDS: tuple[tuple[str, str, str, str], ...] = (
    (
        E2E_TAB_NAME,
        "Optionally preview a Heidelberg .e2e file and save one OCT scan as an .sdb file.",
        "pre_analysis",
        "pre_analysis_soft",
    ),
    (
        SDB_TAB_NAME,
        "Decode raw .sdb scans and create the light.hdr/light.img Analyze pair.",
        "primary",
        "primary_soft",
    ),
    (
        "Segment",
        "Place the fovea and six boundaries, then save nasal and temporal Light_MARKED.",
        "warning",
        "warning_soft",
    ),
    (
        "Flatten",
        "Run the R scripts and diagnostics to generate the _flat_LIGHT Analyze pair.",
        "accent",
        "accent_soft",
    ),
    (
        "MCP/AR",
        "Measure 21 ROIs and build the TIFF stacks and Excel measurements.",
        "success",
        "success_soft",
    ),
    (
        "Create Excel File",
        "Combine rrMCP/AR and ELM-RPE measurements into one workbook.",
        "primary",
        "primary_soft",
    ),
)
