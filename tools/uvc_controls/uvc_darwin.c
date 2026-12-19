/* Adapted from tapsterbot/uvcctl, commit a62b870a825a5977bb73db9aab9086fe2c07e800.
 * Copyright (c) 2026 Tapster Robotics, Inc. MIT; see LICENSE.upstream. */
#include "uvc_darwin.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <mach/mach_error.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/usb/IOUSBLib.h>
#include <CoreFoundation/CoreFoundation.h>

#define UVC_CLASS_VIDEO          14
#define UVC_SUBCLASS_CONTROL     1
#define UVC_CS_INTERFACE         0x24
#define UVC_VC_INPUT_TERMINAL    0x02
#define UVC_VC_PROCESSING_UNIT   0x05
#define UVC_ITT_CAMERA           0x0201

struct uvcx_handle {
    IOUSBDeviceInterface **dev;
    int iface;           // VideoControl interface number
    int camera_terminal;
    int processing_unit;
    uint16_t vendor_id, product_id;
    uint32_t location;
};

static IOUSBDeviceInterface **device_interface(io_service_t svc) {
    IOCFPlugInInterface **plug = NULL;
    SInt32 score;
    kern_return_t kr = IOCreatePlugInInterfaceForService(
        svc, kIOUSBDeviceUserClientTypeID, kIOCFPlugInInterfaceID, &plug, &score);
    if (kr != kIOReturnSuccess || !plug) return NULL;
    IOUSBDeviceInterface **dev = NULL;
    (*plug)->QueryInterface(plug, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID), (LPVOID *)&dev);
    (*plug)->Release(plug);
    return dev;
}

// Returns the VideoControl interface number, or -1 if this isn't a UVC device.
static int control_interface(IOUSBDeviceInterface **dev) {
    IOUSBFindInterfaceRequest req;
    req.bInterfaceClass = UVC_CLASS_VIDEO;
    req.bInterfaceSubClass = UVC_SUBCLASS_CONTROL;
    req.bInterfaceProtocol = kIOUSBFindInterfaceDontCare;
    req.bAlternateSetting = kIOUSBFindInterfaceDontCare;
    io_iterator_t it;
    if ((*dev)->CreateInterfaceIterator(dev, &req, &it) != kIOReturnSuccess) return -1;
    int num = -1;
    io_service_t svc = IOIteratorNext(it);
    if (svc) {
        CFNumberRef ref = (CFNumberRef)IORegistryEntryCreateCFProperty(
            svc, CFSTR("bInterfaceNumber"), kCFAllocatorDefault, 0);
        if (ref) {
            if (!CFNumberGetValue(ref, kCFNumberIntType, &num)) num = -1;
            CFRelease(ref);
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return num;
}

static uint32_t location_of(io_service_t svc) {
    uint32_t loc = 0;
    CFNumberRef ref = (CFNumberRef)IORegistryEntryCreateCFProperty(
        svc, CFSTR("locationID"), kCFAllocatorDefault, 0);
    if (ref) {
        CFNumberGetValue(ref, kCFNumberSInt32Type, &loc);
        CFRelease(ref);
    }
    return loc;
}

static void name_of(io_service_t svc, char *buf, size_t len) {
    buf[0] = 0;
    CFStringRef ref = (CFStringRef)IORegistryEntryCreateCFProperty(
        svc, CFSTR("USB Product Name"), kCFAllocatorDefault, 0);
    if (ref) {
        CFStringGetCString(ref, buf, (CFIndex)len, kCFStringEncodingUTF8);
        CFRelease(ref);
    }
}

// Walks the configuration descriptor to find the real Camera Terminal and
// Processing Unit IDs. Many cameras use 1 and 2, but not all.
static void find_unit_ids(uvcx_handle *h) {
    h->camera_terminal = -1;
    h->processing_unit = -1;
    IOUSBConfigurationDescriptorPtr cfg = NULL;
    if ((*h->dev)->GetConfigurationDescriptorPtr(h->dev, 0, &cfg) != kIOReturnSuccess || !cfg) return;
    const uint8_t *p = (const uint8_t *)cfg;
    int total = USBToHostWord(cfg->wTotalLength);
    int in_vc = 0, found_ct = 0, found_pu = 0;
    for (int off = 0; off + 2 <= total;) {
        int len = p[off], type = p[off + 1];
        if (len < 2 || off + len > total) break;
        if (type == kUSBInterfaceDesc && len >= 9) {
            in_vc = p[off + 2] == h->iface && p[off + 5] == UVC_CLASS_VIDEO &&
                    p[off + 6] == UVC_SUBCLASS_CONTROL;
        } else if (in_vc && type == UVC_CS_INTERFACE && len >= 4) {
            int subtype = p[off + 2];
            if (subtype == UVC_VC_INPUT_TERMINAL && len >= 6 && !found_ct) {
                int tt = p[off + 4] | (p[off + 5] << 8);
                if (tt == UVC_ITT_CAMERA) { h->camera_terminal = p[off + 3]; found_ct = 1; }
            } else if (subtype == UVC_VC_PROCESSING_UNIT && !found_pu) {
                h->processing_unit = p[off + 3];
                found_pu = 1;
            }
        }
        off += len;
    }
}

int uvcx_list(uvcx_info *out, int max) {
    CFMutableDictionaryRef match = IOServiceMatching(kIOUSBDeviceClassName);
    if (!match) return 0;
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != kIOReturnSuccess) return 0;
    int n = 0;
    io_service_t svc;
    while ((svc = IOIteratorNext(it))) {
        IOUSBDeviceInterface **dev = device_interface(svc);
        if (dev) {
            if (control_interface(dev) >= 0 && n < max) {
                uvcx_info *info = &out[n++];
                memset(info, 0, sizeof(*info));
                (*dev)->GetDeviceVendor(dev, &info->vid);
                (*dev)->GetDeviceProduct(dev, &info->pid);
                info->location = location_of(svc);
                name_of(svc, info->name, sizeof(info->name));
            }
            (*dev)->Release(dev);
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return n;
}

uvcx_handle *uvcx_open(uint32_t location) {
    CFMutableDictionaryRef match = IOServiceMatching(kIOUSBDeviceClassName);
    if (!match) return NULL;
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != kIOReturnSuccess) return NULL;
    uvcx_handle *h = NULL;
    io_service_t svc;
    while (!h && (svc = IOIteratorNext(it))) {
        if (location_of(svc) == location) {
            IOUSBDeviceInterface **dev = device_interface(svc);
            if (dev) {
                int iface = control_interface(dev);
                if (iface >= 0) {
                    h = calloc(1, sizeof(*h));
                    h->dev = dev;
                    h->iface = iface;
                    h->location = location;
                    (*dev)->GetDeviceVendor(dev, &h->vendor_id);
                    (*dev)->GetDeviceProduct(dev, &h->product_id);
                    find_unit_ids(h);
                } else {
                    (*dev)->Release(dev);
                }
            }
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return h;
}

void uvcx_close(uvcx_handle *h) {
    if (!h) return;
    if (h->dev) (*h->dev)->Release(h->dev);
    free(h);
}

int uvcx_camera_terminal(uvcx_handle *h) { return h ? h->camera_terminal : -1; }
int uvcx_processing_unit(uvcx_handle *h) { return h ? h->processing_unit : -1; }

int uvcx_xfer(uvcx_handle *h, int request, int unit, int selector, int size, uint8_t *data) {
    if (!h || !h->dev) return UVCX_ERR_NO_DEVICE;
    /* This isolated build has no write or ownership-acquisition path. */
    if (!(request == 0x81 || request == 0x82 || request == 0x83 ||
          request == 0x84 || request == 0x86 || request == 0x87) ||
        unit <= 0 || size <= 0 || size > 8) return UVCX_ERR_REQUEST;
    IOUSBDevRequest req;
    req.bmRequestType = USBmakebmRequestType(kUSBIn, kUSBClass, kUSBInterface);
    req.bRequest = (UInt8)request;
    req.wValue = (UInt16)(selector << 8);
    req.wIndex = (UInt16)((unit << 8) | h->iface);
    req.wLength = (UInt16)size;
    req.wLenDone = 0;
    req.pData = data;

    kern_return_t kr = (*h->dev)->DeviceRequest(h->dev, &req);
    if (kr != kIOReturnSuccess) {
        fprintf(stderr, "GET request=0x%02x unit=%d selector=0x%02x error=0x%08x %s\n",
                request, unit, selector, kr, mach_error_string(kr));
        if (kr == kIOReturnExclusiveAccess || kr == kIOReturnNotOpen ||
            kr == kIOReturnNotPermitted) return -3;
    }
    if (kr == kIOReturnSuccess && req.wLenDone != (UInt32)size) return -4;
    return kr == kIOReturnSuccess ? UVCX_OK : UVCX_ERR_REQUEST;
}

static int read_number(uvcx_handle *h, int request, int unit, int selector, int size, uint32_t *value) {
    uint8_t data[4] = {0};
    if (size < 1 || size > 4) return UVCX_ERR_REQUEST;
    int rc = uvcx_xfer(h, request, unit, selector, size, data);
    if (rc != UVCX_OK) return rc;
    *value = 0;
    for (int i = 0; i < size; ++i) *value |= (uint32_t)data[i] << (8*i);
    return UVCX_OK;
}

int uvcx_set_verified(uvcx_handle *h, const char *name, uint32_t value) {
    if (!h || !h->dev || h->vendor_id != UVCX_TARGET_VENDOR || h->product_id != UVCX_TARGET_PRODUCT ||
        h->location != UVCX_TARGET_LOCATION || h->camera_terminal <= 0 || h->processing_unit <= 0) {
        fprintf(stderr, "Refusing write: exact device identity/descriptors not established\n");
        return UVCX_ERR_REQUEST;
    }
    int unit, selector, size, kind;
    if (!strcmp(name, "exposure_auto")) { unit=h->camera_terminal; selector=2; size=1; kind=0; }
    else if (!strcmp(name, "exposure_absolute")) { unit=h->camera_terminal; selector=4; size=4; kind=1; }
    else if (!strcmp(name, "white_balance_auto")) { unit=h->processing_unit; selector=11; size=1; kind=2; }
    else if (!strcmp(name, "white_balance_temperature")) { unit=h->processing_unit; selector=10; size=2; kind=3; }
    else { fprintf(stderr, "Refusing write: control is not allowlisted\n"); return UVCX_ERR_REQUEST; }

    uint32_t info, before;
    if (read_number(h,0x86,unit,selector,1,&info) || read_number(h,0x81,unit,selector,size,&before)) return UVCX_ERR_REQUEST;
    printf("before control=%s current=%u info=0x%x requested=%u\n",name,before,info,value);
    fflush(stdout);
    if ((info & 3) != 3 || (info & 4)) {
        fprintf(stderr,"Refusing write: GET/SET unsupported or control disabled\n"); return UVCX_ERR_REQUEST;
    }
    if (kind == 0) {
        uint32_t supported;
        if (read_number(h,0x84,unit,selector,size,&supported)) return UVCX_ERR_REQUEST;
        printf("supported_exposure_modes=0x%x\n",supported);
        if (!(value==1 || value==2 || value==4 || value==8) || !(supported & value)) return UVCX_ERR_REQUEST;
    } else if (kind == 2) {
        if (value > 1) return UVCX_ERR_REQUEST;
    } else {
        uint32_t automatic, minimum, maximum, step;
        int auto_selector = kind == 1 ? 2 : 11;
        if (read_number(h,0x81,unit,auto_selector,1,&automatic)) return UVCX_ERR_REQUEST;
        if (automatic != (kind == 1 ? 1U : 0U)) {
            fprintf(stderr,"Refusing write: disable the governing automatic mode explicitly first (current=%u)\n",automatic);
            return UVCX_ERR_REQUEST;
        }
        if (read_number(h,0x82,unit,selector,size,&minimum) ||
            read_number(h,0x83,unit,selector,size,&maximum) ||
            read_number(h,0x84,unit,selector,size,&step)) return UVCX_ERR_REQUEST;
        printf("range minimum=%u maximum=%u step=%u\n",minimum,maximum,step);
        if (value < minimum || value > maximum || (step && (value-minimum)%step)) {
            fprintf(stderr,"Refusing write: requested value is outside the advertised range\n"); return UVCX_ERR_REQUEST;
        }
    }
    uint8_t data[4] = {0};
    for (int i=0;i<size;++i) data[i]=(uint8_t)(value>>(8*i));
    IOUSBDevRequest req = {0};
    req.bmRequestType=USBmakebmRequestType(kUSBOut,kUSBClass,kUSBInterface);
    req.bRequest=0x01;
    req.wValue=(UInt16)(selector<<8);
    req.wIndex=(UInt16)((unit<<8)|h->iface);
    req.wLength=(UInt16)size;
    req.pData=data;
    fflush(stdout);
    kern_return_t kr=(*h->dev)->DeviceRequest(h->dev,&req);
    if (kr != kIOReturnSuccess || req.wLenDone != (UInt32)size) {
        fprintf(stderr,"SET failed error=0x%08x %s bytes=%u; no retry or fallback\n",kr,mach_error_string(kr),req.wLenDone);
        return UVCX_ERR_REQUEST;
    }
    uint32_t actual;
    if (read_number(h,0x81,unit,selector,size,&actual)) {
        fprintf(stderr,"SET sent but read-back failed; state requires explicit review\n"); return UVCX_ERR_REQUEST;
    }
    printf("after control=%s requested=%u actual=%u verified=%s\n",name,value,actual,actual==value?"true":"false");
    if (actual != value) { fprintf(stderr,"Read-back mismatch; no automatic restoration\n"); return UVCX_ERR_REQUEST; }
    return UVCX_OK;
}
