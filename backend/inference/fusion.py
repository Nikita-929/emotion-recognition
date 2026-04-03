def fuse_va(va_visual, va_audio, alpha=0.6):
    return alpha*va_visual + (1-alpha)*va_audio
