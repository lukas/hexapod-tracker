/* GET-only task adapter. Selectors/sizes from uvc/backend_darwin.go. */
#include "uvc_darwin.h"
#include <stdio.h>
#include <stdint.h>

struct control { const char *name; int terminal, selector, size; };
static const struct control controls[] = {
    {"exposure_auto", 1, 0x02, 1},
    {"exposure_absolute_100us", 1, 0x04, 4},
    {"gain", 0, 0x04, 2},
    {"backlight_compensation", 0, 0x01, 2},
    {"white_balance_auto", 0, 0x0b, 1},
    {"white_balance_temperature_K", 0, 0x0a, 2},
};
int main(void) {
    uvcx_info devices[32], selected = {0};
    int count = uvcx_list(devices, 32), matches = 0;
    for (int i = 0; i < count; ++i) {
        if (devices[i].vid == UVCX_TARGET_VENDOR && devices[i].pid == UVCX_TARGET_PRODUCT &&
            devices[i].location == UVCX_TARGET_LOCATION) {
            selected = devices[i]; matches++;
        }
    }
    if (matches != 1) { fprintf(stderr, "Expected one exact 32e4:0362 at 0x01100000, found %d\n", matches); return 2; }
    printf("device=%s vid=%u pid=%u location=0x%08x\n", selected.name, selected.vid, selected.pid, selected.location);
    uvcx_handle *h = uvcx_open(selected.location);
    if (!h) { fprintf(stderr, "Could not obtain device metadata handle\n"); return 3; }
    int ct = uvcx_camera_terminal(h), pu = uvcx_processing_unit(h);
    printf("descriptor_camera_terminal=%d processing_unit=%d\n", ct, pu);
    if (ct <= 0 || pu <= 0) { fprintf(stderr, "Missing descriptor unit IDs; refusing guessed IDs\n"); uvcx_close(h); return 4; }
    const int requests[] = {0x86,0x81,0x82,0x83,0x84,0x87};
    const char *names[] = {"INFO","CUR","MIN","MAX","RES","DEF"};
    unsigned supported=0, current_failures=0;
    for (unsigned i = 0; i < sizeof controls / sizeof controls[0]; ++i) {
        for (unsigned j = 0; j < sizeof requests / sizeof requests[0]; ++j) {
            uint8_t data[8] = {0};
            int size = j == 0 ? 1 : controls[i].size;
            int rc = uvcx_xfer(h, requests[j], controls[i].terminal ? ct : pu, controls[i].selector, size, data);
            printf("%s %s rc=%d", controls[i].name, names[j], rc);
            if (rc == 0) {
                uint32_t value = 0;
                for (int b = 0; b < size; ++b) value |= (uint32_t)data[b] << (8*b);
                printf(" value=%u hex=0x%x",value,value);
            }
            printf("\n"); fflush(stdout);
            if (rc == -3) { uvcx_close(h); return 5; }
            if (j == 0 && (rc != 0 || !(data[0] & 1))) break;
            if (j == 0) supported++;
            if (j == 1 && rc != 0) current_failures++;
        }
    }
    uvcx_close(h);
    if (!supported || current_failures) {
        fprintf(stderr,"Query incomplete: supported=%u current_read_failures=%u\n",supported,current_failures);
        return 6;
    }
    return 0;
}
