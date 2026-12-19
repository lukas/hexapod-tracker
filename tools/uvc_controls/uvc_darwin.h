/* Adapted from tapsterbot/uvcctl, commit a62b870a825a5977bb73db9aab9086fe2c07e800.
 * Copyright (c) 2026 Tapster Robotics, Inc. MIT; see LICENSE.upstream. */
// IOKit layer for sending raw UVC control requests on macOS.
//
// Talks to the camera with USB control transfers on the VideoControl
// interface, so it works alongside AVFoundation (which owns the video
// stream) without detaching any driver.
#ifndef UVCCTL_UVC_DARWIN_H
#define UVCCTL_UVC_DARWIN_H

#include <stdint.h>

#define UVCX_TARGET_VENDOR 0x32e4
#define UVCX_TARGET_PRODUCT 0x0362
#define UVCX_TARGET_LOCATION 0x01100000

#define UVCX_OK            0
#define UVCX_ERR_NO_DEVICE -1
#define UVCX_ERR_REQUEST   -2

typedef struct {
    uint16_t vid;
    uint16_t pid;
    uint32_t location;   // IOKit locationID; stable while plugged into the same port
    char     name[128];  // USB product string
} uvcx_info;

typedef struct uvcx_handle uvcx_handle;

// Fills up to max entries with every USB device that has a UVC
// VideoControl interface. Returns the number found.
int uvcx_list(uvcx_info *out, int max);

// Obtains an IOKit metadata handle; does not call USBDeviceOpen or claim interfaces.
uvcx_handle *uvcx_open(uint32_t location);
void uvcx_close(uvcx_handle *h);

// Camera Terminal and Processing Unit IDs, read from the device's
// class-specific descriptors; returns -1 when unavailable.
int uvcx_camera_terminal(uvcx_handle *h);
int uvcx_processing_unit(uvcx_handle *h);

// One GET-only UVC class request. SET is always refused by this function.
// data holds size bytes, little-endian. Returns UVCX_OK or an error.
int uvcx_xfer(uvcx_handle *h, int request, int unit, int selector, int size, uint8_t *data);

// Explicit allowlisted write to 32e4:0362 at location 0x01100000 only.
// Reads capabilities/current value first and verifies GET_CUR after one SET.
int uvcx_set_verified(uvcx_handle *h, const char *name, uint32_t value);

#endif
