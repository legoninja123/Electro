# Converts captured .bmp frames to .png:  powershell -File tools\bmp2png.ps1 a.bmp b.bmp ...
Add-Type -AssemblyName System.Drawing
foreach ($f in $args) {
    $full = (Resolve-Path $f).Path
    $img = [System.Drawing.Bitmap]::FromFile($full)
    $img.Save([System.IO.Path]::ChangeExtension($full, ".png"), [System.Drawing.Imaging.ImageFormat]::Png)
    $img.Dispose()
}
