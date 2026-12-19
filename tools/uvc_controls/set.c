#include "uvc_darwin.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>

int main(int argc, char **argv) {
    const char *usage="Usage: uvc-set-verified set CONTROL DECIMAL_VALUE\nControls: exposure_auto, exposure_absolute (100us), white_balance_auto, white_balance_temperature (K)\nExact device only: 32e4:0362 at 0x01100000. One explicit SET with GET verification; no retries.\n";
    if (argc == 2 && !strcmp(argv[1],"--help")) { fputs(usage,stdout); return 0; }
    if (argc != 4 || strcmp(argv[1],"set")) { fputs(usage,stderr); return 2; }
    if (strcmp(argv[2],"exposure_auto") && strcmp(argv[2],"exposure_absolute") &&
        strcmp(argv[2],"white_balance_auto") && strcmp(argv[2],"white_balance_temperature")) {
        fprintf(stderr,"Control is not allowlisted\n"); return 2;
    }
    if (!argv[3][0]) return 2;
    for (const char *p=argv[3];*p;++p) if (*p<'0'||*p>'9') { fprintf(stderr,"Value must be unsigned decimal\n"); return 2; }
    errno=0; char *end=NULL; unsigned long parsed=strtoul(argv[3],&end,10);
    if (errno || *end || parsed>UINT32_MAX) return 2;
    uvcx_info devices[32], selected={0};
    int count=uvcx_list(devices,32),matches=0;
    for (int i=0;i<count;++i) if (devices[i].vid==UVCX_TARGET_VENDOR && devices[i].pid==UVCX_TARGET_PRODUCT && devices[i].location==UVCX_TARGET_LOCATION) {
        selected=devices[i]; matches++;
    }
    if (matches!=1) { fprintf(stderr,"Expected one exact overhead camera, found %d\n",matches); return 3; }
    printf("device=%s vid=%04x pid=%04x location=0x%08x\n",selected.name,selected.vid,selected.pid,selected.location);
    uvcx_handle *h=uvcx_open(selected.location);
    if (!h) { fprintf(stderr,"No metadata handle\n"); return 3; }
    int rc=uvcx_set_verified(h,argv[2],(uint32_t)parsed);
    uvcx_close(h);
    return rc==UVCX_OK ? 0 : 4;
}
