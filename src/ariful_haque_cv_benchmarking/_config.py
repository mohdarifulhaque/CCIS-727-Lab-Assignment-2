"""Internal, fixed benchmark settings.

These constants are deliberately *not* part of the public API: users of the
package only supply the four arguments of
:func:`benchmark_image_classification`. Keeping them fixed guarantees that every
dataset is benchmarked under exactly the same protocol, and every value is
written to ``run_configuration.json`` for each run.
"""

PACKAGE_NAME = "Ariful_Haque_CV_Benchmarking"
IMPORT_NAME = "ariful_haque_cv_benchmarking"
__version__ = "1.0.0"

# Image standardisation
IMAGE_SIZE = 64                     # every image becomes IMAGE_SIZE x IMAGE_SIZE
PAD_VALUE = 0                       # letterbox padding colour (black)

# Splitting / reproducibility
RANDOM_SEED = 42
TEST_SIZE = 0.20                    # 80 % train / 20 % test, stratified
RECOMMENDED_MIN_PER_CLASS = 5       # below this a warning is raised
ABSOLUTE_MIN_PER_CLASS = 2          # below this a class is dropped (cannot be stratified)

# CNN training protocol
CNN_MAX_EPOCHS = 20
CNN_BATCH_SIZE = 32
CNN_PATIENCE = 3
CNN_LEARNING_RATE = 1e-3
CNN_VALIDATION_FRACTION = 0.10      # drawn from the *training* portion only
CNN_DROPOUT = 0.30

# Output location (relative to the current working directory)
OUTPUT_DIR_NAME = "benchmark_results"

VALID_DATASET_TYPES = ("folder", "csv", "json", "array")
VALID_COLOR_MODES = ("grayscale", "rgb")
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
IMAGE_PATH_FIELD = "image_path"
