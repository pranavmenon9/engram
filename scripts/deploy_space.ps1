<#
Publishes the last COMMIT of this repo to a Hugging Face Space (Docker SDK).

  .\scripts\deploy_space.ps1 -Space your-hf-username/engram

Why a script: a Space is its own git repo and wants a README.md that starts with a small YAML block
(sdk: docker, app_port: 7860). We don't want that block on the GitHub README, so we build a clean copy
of the committed files in a temp folder, put the block on top of the README there, and push that.
Authentication is yours: git will ask for your Hugging Face username and an access token with
WRITE permission (create one at https://huggingface.co/settings/tokens). Nothing is stored by this script.
#>
param([Parameter(Mandatory = $true)][string]$Space, [switch]$DryRun)

$ErrorActionPreference = "Stop"
$root = (git rev-parse --show-toplevel).Trim()
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("engram-space-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null

# committed files only: uncommitted changes and ignored files (.env, data/) never get uploaded
$zip = Join-Path $tmp "src.zip"
git -C $root archive --format=zip -o $zip HEAD
Expand-Archive $zip -DestinationPath $tmp
Remove-Item $zip

$front = @"
---
title: Engram
emoji: $([char]::ConvertFromUtf32(0x1F9E0))
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

"@
$readme = Join-Path $tmp "README.md"
# write UTF-8 WITHOUT a byte-order mark: a BOM in front of the "---" breaks the Space's YAML block
$body = [IO.File]::ReadAllText($readme, [Text.Encoding]::UTF8)
[IO.File]::WriteAllText($readme, $front.Replace("`r`n", "`n") + $body, (New-Object Text.UTF8Encoding($false)))

if ($DryRun) {
    Write-Host "Dry run: files that would be uploaded are in $tmp"
    [IO.File]::ReadAllLines($readme)[0..11]
    Get-ChildItem $tmp -Name
    return
}
Push-Location $tmp
git init -q -b main
git add -A
git -c user.name="deploy" -c user.email="deploy@localhost" commit -q -m "Deploy"
Write-Host "Pushing to https://huggingface.co/spaces/$Space ..."
git push --force "https://huggingface.co/spaces/$Space" main
Pop-Location
Remove-Item -Recurse -Force $tmp
Write-Host "Done. Watch the build log on the Space's page (first build takes several minutes)."
