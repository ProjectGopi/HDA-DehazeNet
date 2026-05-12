Add-Type -AssemblyName System.IO.Compression.FileSystem
$a = [System.IO.Compression.ZipFile]::OpenRead('c:\Gopi\Project\HDA-DehazeNet\Report Template_Inhouse\Thesis_Upload.zip')
foreach($e in $a.Entries){ Write-Host $e.FullName }
$a.Dispose()
