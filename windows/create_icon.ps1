param(
    [Parameter(Mandatory=$true)] [string]$Png,
    [Parameter(Mandatory=$true)] [string]$Ico
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
$source = [System.Drawing.Bitmap]::FromFile((Resolve-Path -LiteralPath $Png).Path)
# Tk 8.6 on Windows can use the first ICO entry for both window icons.
$frames = @(32, 16, 24, 48, 64, 128, 256)
$stream = [IO.MemoryStream]::new()
$writer = [IO.BinaryWriter]::new($stream)
$payloads = [Collections.Generic.List[byte[]]]::new()
try {
    if ($source.Width -ne $source.Height -or $source.Width -lt 256) {throw "Expected a square PNG of at least 256 px."}
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]$frames.Count)
    $offset = 6 + 16 * $frames.Count
    foreach ($n in $frames) {
        $bmp = [Drawing.Bitmap]::new($n, $n, [Drawing.Imaging.PixelFormat]::Format32bppArgb)
        $g = [Drawing.Graphics]::FromImage($bmp)
        $part = [IO.MemoryStream]::new()
        try {
            $g.CompositingMode = [Drawing.Drawing2D.CompositingMode]::SourceCopy
            $g.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $g.PixelOffsetMode = [Drawing.Drawing2D.PixelOffsetMode]::HighQuality
            $g.DrawImage($source, [Drawing.Rectangle]::new(0,0,$n,$n), 0,0,$source.Width,$source.Height,[Drawing.GraphicsUnit]::Pixel)
            $bmp.Save($part, [Drawing.Imaging.ImageFormat]::Png)
            $payloads.Add($part.ToArray())
            $writer.Write([byte]($n % 256))
            $writer.Write([byte]($n % 256))
            $writer.Write([uint16]0)
            $writer.Write([uint16]1)
            $writer.Write([uint16]32)
            $writer.Write([uint32]$part.Length)
            $writer.Write([uint32]$offset)
            $offset += $part.Length
        } finally {
            $part.Dispose()
            $g.Dispose()
            $bmp.Dispose()
        }
    }
    foreach ($frame in $payloads) {$writer.Write([byte[]]$frame)}
    $writer.Flush()
    $out = [IO.File]::Open([IO.Path]::GetFullPath($Ico), [IO.FileMode]::CreateNew)
    try {
        $stream.Position = 0
        $stream.CopyTo($out)
    } finally {$out.Dispose()}
} finally {
    $writer.Dispose()
    $stream.Dispose()
    $source.Dispose()
}
