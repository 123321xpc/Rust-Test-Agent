param([string]$Query = "cross-file localization program repair", [int]$PerPage = 25)

$mailto = "mailto=research@example.com"

# OpenAlex source IDs for top software-engineering venues.
$venues = @{
  "ICSE"          = "S1077718012"
  "ESEC/FSE"      = "S4363608883"
  "ASE"           = "S4363608212"
  "MSR"           = "S7407088599"
  "ICPC"          = "S7407088527"
  "SANER"         = "S4210237184"
  "ICSME"         = "S4210191218"
  "ESEM"          = "S4210191217"
  "TOSEM"         = "S4210150602"
  "TSE"           = "S133672556"
  "EMSE"          = "S4406496274"
  "JSS"           = "S470813206"
}

$enc = [uri]::EscapeDataString($Query)
$all = @()

foreach ($k in $venues.Keys) {
  $sid = $venues[$k]
  $url = "https://api.openalex.org/works?filter=primary_location.source.id:$sid,publication_year:>2021&search=$enc&per-page=$PerPage&$mailto"
  try {
    $r = Invoke-RestMethod -Uri $url -TimeoutSec 45
    foreach ($w in $r.results) {
      $all += [pscustomobject]@{
        venue = $k
        year  = $w.publication_year
        title = $w.title
        cited = $w.cited_by_count
        doi   = $w.doi
        url   = $w.primary_location.landing_page_url
      }
    }
    Write-Output ("{0,-10} total={1}" -f $k, $r.meta.count)
  } catch {
    Write-Output ("{0,-10} FAIL {1}" -f $k, $_.Exception.Message)
  }
  Start-Sleep -Milliseconds 700
}

$all | Sort-Object -Property @{Expression='cited';Descending=$true}, @{Expression='year';Descending=$true} |
  Format-Table -AutoSize -Wrap -Property venue, year, cited, title
