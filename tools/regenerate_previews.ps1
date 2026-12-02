Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$imageDir = Join-Path $root 'data\images'
$annPath = Join-Path $root 'data\annotations.csv'
$detPath = Join-Path $root 'outputs\detections.json'
$outDir = Join-Path $root 'tight_previews'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$annotations = Import-Csv -LiteralPath $annPath
$detections = Get-Content -LiteralPath $detPath -Raw | ConvertFrom-Json

function Safe-Name([string]$name) {
    return ($name -replace ' ', '_' -replace '\.', '_')
}

function Draw-Boxes($bitmap, $boxes, $color, [int]$inset = 0) {
    $g = [System.Drawing.Graphics]::FromImage($bitmap)
    $pen = New-Object System.Drawing.Pen($color, 1)
    foreach ($box in $boxes) {
        $x1 = [int]$box[0] + $inset; $y1 = [int]$box[1] + $inset
        $x2 = [int]$box[2] - $inset; $y2 = [int]$box[3] - $inset
        if ($x2 -le $x1 -or $y2 -le $y1) { continue }
        $g.DrawRectangle($pen, $x1, $y1, $x2 - $x1, $y2 - $y1)
    }
    $pen.Dispose(); $g.Dispose()
}

foreach ($group in ($annotations | Group-Object image)) {
    $name = $group.Name
    $source = Join-Path $imageDir $name
    if (-not (Test-Path -LiteralPath $source)) { continue }
    $base = [System.Drawing.Bitmap]::new($source)

    $gt = @($group.Group | ForEach-Object { ,@([int]$_.x1,[int]$_.y1,[int]$_.x2,[int]$_.y2) })
    foreach ($detector in @('haar','yolo')) {
        $canvas = [System.Drawing.Bitmap]::new($base.Width, $base.Height, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $copyGraphics = [System.Drawing.Graphics]::FromImage($canvas)
        $copyGraphics.DrawImage($base, 0, 0, $base.Width, $base.Height)
        $copyGraphics.Dispose()
        $key = "$name|original|$detector"
        $boxes = @()
        $property = $detections.PSObject.Properties[$key]
        if ($null -ne $property) { $boxes = @($property.Value) }
        $color = if ($detector -eq 'haar') { [System.Drawing.Color]::Blue } else { [System.Drawing.Color]::Lime }
        # Inset detector boxes so overlapping green/blue and red borders remain visible.
        Draw-Boxes $canvas $boxes $color 3
        # Draw ground truth last so its red border remains visible over detector boxes.
        Draw-Boxes $canvas $gt ([System.Drawing.Color]::Red)
        $out = Join-Path $outDir ("$(Safe-Name $name)_$detector.jpg")
        $tmp = Join-Path $env:TEMP ("face_preview_" + [guid]::NewGuid().ToString('N') + '.jpg')
        $canvas.Save($tmp, [System.Drawing.Imaging.ImageFormat]::Jpeg)
        $canvas.Dispose()
        Copy-Item -LiteralPath $tmp -Destination $out -Force
        Remove-Item -LiteralPath $tmp -Force
    }
    $base.Dispose()
}

Write-Output 'Preview images regenerated.'
