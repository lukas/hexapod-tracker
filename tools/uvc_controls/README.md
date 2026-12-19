# Explicit UVC controls for the overhead camera

These macOS tools query the existing camera and perform one explicitly named
exposure or white-balance write at a time. They do not capture video, change
camera ownership, open/seize a USB device or interface, reset the device, or
modify the camera server. Nothing runs automatically at startup.

The target identity is the contract in `uvc_darwin.h`: VID/PID `32e4:0362`, USB
location `0x01100000`, corresponding to AVFoundation stable ID
`0x110000032e40362` (`12MP AF Camera`). Moving USB ports makes the tool fail;
it never selects another camera by slot or name. The contract is tested with
a fake USB transport. No tests open or query hardware.

Build and run checks from the tracker checkout:

```sh
make -C tools/uvc_controls check
.state/uvc-controls/uvc-query
```

The query reports descriptor-derived unit IDs, capabilities, current values,
ranges and defaults for exposure, gain, backlight and white balance. Querying
is read-only; the second command above contacts the camera. Build output goes
to the ignored `.state/uvc-controls` directory.

A write requires an explicit control and unsigned decimal value:

```sh
.state/uvc-controls/uvc-set-verified set exposure_auto 1
.state/uvc-controls/uvc-set-verified set exposure_absolute 250
```

Run commands separately, while the robot is disarmed, and inspect settled
frames from the existing camera owner after each successful command. The only
writable controls are `exposure_auto`, `exposure_absolute` (100 µs units),
`white_balance_auto`, and `white_balance_temperature` (kelvin). The setter
checks the exact device, reads capabilities/current value, checks the reported
mode or numeric range, sends one SET, then requires matching GET_CUR read-back.
It refuses an exposure-time write unless exposure mode is manual (`1`), and a
temperature write unless automatic white balance is off (`0`). A failed write
or verification returns nonzero without retry or fallback. Verification failure
can follow an applied SET: review the picture/state before another command.

Disable the relevant automatic mode before setting a numeric value. To restore
a saved configuration, restore numeric values with automation disabled, then
restore the saved automatic modes last. No settings are saved or restored by
the tool itself. Gain and backlight are query-only.

Matching read-back does not establish optical equivalence. In the December 19
intervention, auto mode reported exposure `78`, but explicitly writing `78`
after switching to manual substantially darkened the image. Manual WB with an
explicit `5000` K produced a green image despite matching read-back, so automatic
WB was restored. Exposure `250` (25 ms), WB auto on, was subsequently used for a
successful short tracked physical retry. These are observations for that scene,
not portable defaults or proof of what caused the original brightness jump.
Evidence: [camera intervention in Labbook](https://labbook.l2k.dev/#event=hexapod2-camera-uvc-intervention-20261219T082031Z).

## Provenance

The IOKit adapter is adapted from
[`tapsterbot/uvcctl`](https://github.com/tapsterbot/uvcctl/tree/a62b870a825a5977bb73db9aab9086fe2c07e800),
`uvc/uvc_darwin.c` and `.h`, copyright 2026 Tapster Robotics, Inc., under
the MIT license retained in `LICENSE.upstream`. Control selectors/sizes follow
that revision's `uvc/backend_darwin.go`. The adaptation removes device-open and
seize fallbacks and guessed unit IDs, keeps the query API GET-only, and adds
the exact-device four-control setter with verification. This preserves the
validated capability previously confined to an experiment's temporary tool;
it adds no capture/server API or automatic writes.
