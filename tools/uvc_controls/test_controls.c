/* Mechanics-only checks: every transfer targets this in-memory fake device.
 * No enumeration, capture session, USB open, or real DeviceRequest is called. */
#include <assert.h>
#include "uvc_darwin.c"

static uint32_t exposure_mode, exposure, wb_auto, wb_temperature;
static unsigned transfers, writes, info;
static int ignore_write, fail_write, short_read;
static int fail_configuration;

static IOReturn fake_configuration(void *self, UInt8 index, IOUSBConfigurationDescriptorPtr *out) {
    (void)self; assert(index==0);
    /* Another VideoControl interface comes first; its IDs must be ignored. */
    static uint8_t bytes[] = {
        9,2,51,0,2,1,0,0,0,
        9,4,1,0,0,14,1,0,0, 8,0x24,2,9,1,2,0,0, 4,0x24,5,10,
        9,4,0,0,0,14,1,0,0, 8,0x24,2,1,1,2,0,0, 4,0x24,5,3,
    };
    if (fail_configuration) return kIOReturnError;
    *out=(IOUSBConfigurationDescriptorPtr)bytes;
    return kIOReturnSuccess;
}

static IOReturn fake_request(void *self, IOUSBDevRequest *r) {
    (void)self;
    transfers++;
    int unit = r->wIndex >> 8, selector = r->wValue >> 8;
    uint32_t *state = NULL;
    if (unit == 1 && selector == 2) state = &exposure_mode;
    if (unit == 1 && selector == 4) state = &exposure;
    if (unit == 3 && selector == 11) state = &wb_auto;
    if (unit == 3 && selector == 10) state = &wb_temperature;
    assert(state && (r->wIndex & 255) == 0);
    if (r->bRequest == 1) {
        assert(r->bmRequestType == USBmakebmRequestType(kUSBOut,kUSBClass,kUSBInterface));
        writes++;
        if (fail_write) return kIOReturnExclusiveAccess;
        uint32_t value = 0;
        for (unsigned i=0;i<r->wLength;i++) value |= (uint32_t)((uint8_t *)r->pData)[i] << (8*i);
        if (!ignore_write) *state = value;
    } else {
        assert(r->bmRequestType == USBmakebmRequestType(kUSBIn,kUSBClass,kUSBInterface));
        uint32_t value = *state;
        switch (r->bRequest) {
            case 0x86: value = info; break;
            case 0x82: value = unit == 1 ? 1 : 1800; break;
            case 0x83: value = unit == 1 ? 5000 : 10000; break;
            case 0x84: value = unit == 1 && selector == 2 ? 9 : 1; break;
            default: assert(r->bRequest == 0x81);
        }
        for (unsigned i=0;i<r->wLength;i++) ((uint8_t *)r->pData)[i] = (uint8_t)(value >> (8*i));
    }
    r->wLenDone = short_read ? 0 : r->wLength;
    return kIOReturnSuccess;
}

static void reset_fake(void) {
    exposure_mode=8; exposure=78; wb_auto=1; wb_temperature=5000;
    transfers=0; writes=0; info=3;
    ignore_write=0; fail_write=0; short_read=0;
}

int main(void) {
    IOUSBDeviceInterface device = {0};
    device.DeviceRequest = fake_request;
    device.GetConfigurationDescriptorPtr = fake_configuration;
    IOUSBDeviceInterface *pointer = &device;
    uvcx_handle h = {.dev=&pointer,.iface=0,.camera_terminal=1,.processing_unit=3,
        .vendor_id=UVCX_TARGET_VENDOR,.product_id=UVCX_TARGET_PRODUCT,.location=UVCX_TARGET_LOCATION};
    reset_fake();
    find_unit_ids(&h);
    assert(h.camera_terminal==1 && h.processing_unit==3);
    fail_configuration=1;
    find_unit_ids(&h);
    assert(h.camera_terminal==-1 && h.processing_unit==-1);
    fail_configuration=0;
    find_unit_ids(&h);
    uint8_t byte=0;
    assert(uvcx_xfer(&h,1,1,2,1,&byte)!=0 && transfers==0); /* query cannot SET */
    h.location++;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && transfers==0);
    h.location=UVCX_TARGET_LOCATION; h.product_id++;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && transfers==0);
    h.product_id=UVCX_TARGET_PRODUCT;
    assert(uvcx_set_verified(&h,"gain",0)!=0 && transfers==0);
    h.camera_terminal=-1;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && transfers==0);
    h.camera_terminal=1;
    assert(uvcx_set_verified(&h,"exposure_absolute",250)!=0 && writes==0);
    assert(uvcx_set_verified(&h,"white_balance_temperature",5000)!=0 && writes==0);
    info=1;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && writes==0);
    info=7;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && writes==0);
    info=3;
    assert(uvcx_set_verified(&h,"exposure_auto",2)!=0 && writes==0); /* unsupported mode */
    assert(uvcx_set_verified(&h,"white_balance_auto",2)!=0 && writes==0);
    assert(uvcx_set_verified(&h,"exposure_auto",1)==0 && exposure_mode==1 && writes==1);
    assert(uvcx_set_verified(&h,"exposure_absolute",5001)!=0 && writes==1);
    assert(uvcx_set_verified(&h,"exposure_absolute",250)==0 && exposure==250 && writes==2);
    assert(uvcx_set_verified(&h,"white_balance_auto",0)==0 && wb_auto==0 && writes==3);
    assert(uvcx_set_verified(&h,"white_balance_temperature",1700)!=0 && writes==3);
    assert(uvcx_set_verified(&h,"white_balance_temperature",4500)==0 && wb_temperature==4500 && writes==4);
    reset_fake(); ignore_write=1;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && writes==1 && transfers==5); /* no retry on mismatch */
    reset_fake(); fail_write=1;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && writes==1 && transfers==4); /* no fallback on conflict */
    reset_fake(); short_read=1;
    assert(uvcx_set_verified(&h,"exposure_auto",1)!=0 && writes==0);
    puts("UVC control guard checks passed using fake transfers only.");
    return 0;
}
