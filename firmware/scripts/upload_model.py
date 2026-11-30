# Adds "pio run -t upload_model": writes model/model.bin into flash at custom_model_offset,
# leaving the app and the other demos' models alone.
Import("env")

offset = env.GetProjectOption("custom_model_offset")
env.AddCustomTarget(
    "upload_model", None,
    '"$UPLOADER" --chip esp32s3 --port "$UPLOAD_PORT" --baud 921600 write-flash %s "$PROJECT_DIR/model/model.bin"' % offset,
    title="Upload model", description="Write model/model.bin at %s" % offset)
