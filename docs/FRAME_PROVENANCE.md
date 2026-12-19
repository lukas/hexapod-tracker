# Camera frame provenance

The camera viewer publishes one immutable packet containing JPEGs, preview,
processing image, native planes, receipt times and sequence identifiers. HTTP
responses (including each MJPEG part) take one packet before encoding/sending;
separate requests can naturally refer to different frames. Native callback
planes are copied and read-only. A single capture remains the device owner.

`X-Frame-Received-Unix` is host wall-clock receipt at entry to the AVFoundation
callback, before copying planes; `X-Frame-Timestamp-Source` names
`avfoundation-callback-receipt`. OpenCV uses `opencv-read-receipt` after read.
Neither is a sensor exposure timestamp. Sensor PTS is explicitly unavailable.
`X-Frame-Captured-Unix` remains a compatibility alias for receipt time, qualified
by the source header. `X-Frame-Published-Unix` is separate publication wall time.
Frame age uses the receipt monotonic clock. Status names these quantities
`frame_received_unix`, `frame_published_unix`, and `frame_timestamp_source`.

`X-Frame-Sequence` counts publications; `X-Frame-Capture-Sequence` counts native
callbacks and can reveal callbacks skipped before publication. Sequences reset
with the owner/capture; retain the existing server run ID. Equal sequences across
requests mean the same published packet, not a newly captured frame. Waiting
placeholders have no receipt time or sensor provenance.

Full-resolution AprilTag detection consumes the latest packet on its own thread,
with no queue to accumulate backlog. Pose corners retain their source packet's
age, dimensions, receipt time and publication sequence. Previews show last-pass
tag IDs without drawing old corners over a newer image. Detection failures have
a separate `detection_error` status field. This retires inline detection that
blocked every published/recorded image, separate mutable image/timestamp fields,
and publication timestamps mislabeled as capture times.

The default output ceiling stays 10 fps; explicitly pass `--output-fps 30` when
wanted, retaining the existing pinned device IDs, capture modes and rotations.
This does not increase a camera's native frame rate or guarantee delivery rate.
At a 15 fps native mode the overhead camera remains capped by that source.
Encoding, CPU and HTTP polling can still limit delivered cadence. Verify distinct
frame sequences and receipt gaps after a supervised service restart.

Run `uv sync --extra dev` and `make check`. Synthetic tests pin native read
identity across later callbacks, interleave encoding with publication, block tag
detection while publishing newer frames, and verify that fresh images cannot
refresh old pose ages. They do not open cameras or establish physical cadence.
