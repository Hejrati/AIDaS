"""Labels shared by workflow navigation, completion badges and the tutorial."""

E2E_TAB_NAME = "E2E pre-analysis"
SDB_TAB_NAME = "Load and Crop .SDB"

WORKFLOW_LABELS: tuple[str, ...] = (
    E2E_TAB_NAME,
    f"1  {SDB_TAB_NAME}",
    "2  Segment",
    "3  Flatten",
    "4  rrMCP/AR",
    "5  Create Excel File",
)
