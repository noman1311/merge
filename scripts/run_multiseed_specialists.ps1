# Resumable runner for the 6 multi-seed specialist checkpoints required by scripts/.
# Usage (from repository root):
#   powershell -ExecutionPolicy Bypass -File scripts/run_multiseed_specialists.ps1

$ErrorActionPreference = 'Stop'

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

$Python = if (Test-Path ".venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

$Jobs = @(
    @{ Name = "codebert_clcdsa_seed2";  Model = "microsoft/codebert-base";  Dataset = "clcdsa"; Seed = 2 },
    @{ Name = "codebert_clcdsa_seed3";  Model = "microsoft/codebert-base";  Dataset = "clcdsa"; Seed = 3 },
    @{ Name = "unixcoder_clcdsa_seed2"; Model = "microsoft/unixcoder-base"; Dataset = "clcdsa"; Seed = 2 },
    @{ Name = "unixcoder_clcdsa_seed3"; Model = "microsoft/unixcoder-base"; Dataset = "clcdsa"; Seed = 3 },
    @{ Name = "unixcoder_bcb_seed2";    Model = "microsoft/unixcoder-base"; Dataset = "bcb";    Seed = 2 },
    @{ Name = "unixcoder_bcb_seed3";    Model = "microsoft/unixcoder-base"; Dataset = "bcb";    Seed = 3 }
)

foreach ($Job in $Jobs) {
    $OutDir = Join-Path "checkpoints" $Job.Name
    $DoneMarker = Join-Path $OutDir ".completed"
    $LogFile = Join-Path "logs" "finetune_$($Job.Name).log"

    if (Test-Path $DoneMarker) {
        Write-Host "[SKIP] $($Job.Name) already completed ($DoneMarker exists)"
        continue
    }

    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Starting $($Job.Name) (model=$($Job.Model), dataset=$($Job.Dataset), seed=$($Job.Seed)) -> $OutDir"
    Write-Host "  Log: $LogFile"

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Python -u clonemerging/training/finetune.py `
        --model_name $Job.Model `
        --dataset_type $Job.Dataset `
        --output_dir $OutDir `
        --epochs 5 `
        --batch_size 32 `
        --lr 2e-5 `
        --max_length 512 `
        --patience 3 `
        --seed $Job.Seed 2>&1 | Tee-Object -FilePath $LogFile
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    if ($rc -ne 0) {
        throw "Training failed for $($Job.Name) with exit code $rc. See $LogFile"
    }

    Set-Content -Path $DoneMarker -Value (Get-Date -Format "o") -Encoding UTF8
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Finished $($Job.Name)"
}

Write-Host "All 6 multi-seed specialists complete."
