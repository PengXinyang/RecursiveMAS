param(
    [Parameter(Mandatory=$true)][string]$Profile,
    [Parameter(Mandatory=$true)][string]$Job,
    [Parameter(Mandatory=$true)][string]$CredentialFile,
    [ValidateSet('Inspect','Refresh')][string]$Action = 'Inspect',
    [string]$Username = 'pengxy26'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
if ($Job -notmatch '^sg-pengxy26-\d{6}-[a-z0-9]+$') { throw 'Invalid job identifier.' }
$portFile = Join-Path $Profile 'DevToolsActivePort'
$debugPort = Get-Content -LiteralPath $portFile -TotalCount 1
$tabs = Invoke-RestMethod -Uri "http://127.0.0.1:$debugPort/json/list" -NoProxy -TimeoutSec 10
$tab = $tabs | Where-Object { $_.type -eq 'page' -and $_.url -match '^https://gpu\.act\.buaa\.edu\.cn/' } | Select-Object -First 1
if (-not $tab) { throw 'The isolated GPU portal tab is unavailable.' }
$socket = [Net.WebSockets.ClientWebSocket]::new()
$socket.Options.Proxy = $null
$timeout = [Threading.CancellationTokenSource]::new([TimeSpan]::FromSeconds(50))
$script:requestId = 0
function Invoke-Cdp([string]$method, [hashtable]$parameters) {
    $script:requestId++
    $request = @{id=$script:requestId; method=$method; params=$parameters} | ConvertTo-Json -Depth 12 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($request)
    $null = $socket.SendAsync([ArraySegment[byte]]::new($bytes), [Net.WebSockets.WebSocketMessageType]::Text, $true, $timeout.Token).GetAwaiter().GetResult()
    $buffer = [byte[]]::new(65536)
    while ($true) {
        $stream = [IO.MemoryStream]::new()
        try {
            do {
                $received = $socket.ReceiveAsync([ArraySegment[byte]]::new($buffer), $timeout.Token).GetAwaiter().GetResult()
                if ($received.MessageType -eq [Net.WebSockets.WebSocketMessageType]::Close) { throw 'Browser connection closed.' }
                $stream.Write($buffer, 0, $received.Count)
            } while (-not $received.EndOfMessage)
            $response = [Text.Encoding]::UTF8.GetString($stream.ToArray()) | ConvertFrom-Json
        } finally { $stream.Dispose() }
        if ($response.id -ne $script:requestId) { continue }
        if ($response.error -or $response.result.exceptionDetails) { throw 'Scoped portal operation failed.' }
        return $response.result
    }
}
function Evaluate([string]$expression) {
    (Invoke-Cdp 'Runtime.evaluate' @{expression=$expression; returnByValue=$true; awaitPromise=$true; userGesture=$true}).result.value
}
try {
    $null = $socket.ConnectAsync([uri]$tab.webSocketDebuggerUrl, $timeout.Token).GetAwaiter().GetResult()
    $expected = "/portal/jobs/detail/$Job"
    $page = Evaluate '({origin:location.origin,path:location.pathname})'
    if ($page.origin -ne 'https://gpu.act.buaa.edu.cn') { throw 'Unexpected portal origin.' }
    if ($page.path -ne '/auth' -and $page.path -ne $expected) { throw 'Unexpected portal job; refusing to inspect it.' }
    if ($Action -eq 'Refresh' -and $page.path -ne '/auth') {
        $null = Invoke-Cdp 'Page.reload' @{}
        Start-Sleep -Seconds 4
    }
    $page = Evaluate '({origin:location.origin,path:location.pathname})'
    if ($page.path -eq '/auth') {
        $plain = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($CredentialFile), $null, [Security.Cryptography.DataProtectionScope]::CurrentUser)
        try { $secret = [Text.Encoding]::UTF8.GetString($plain) | ConvertFrom-Json }
        finally { [Array]::Clear($plain, 0, $plain.Length) }
        $login = @{username=$Username; password=$secret.portal} | ConvertTo-Json -Compress
        $expression = @'
(async () => {
 if(location.origin !== 'https://gpu.act.buaa.edu.cn' || location.pathname !== '/auth') throw Error('Origin');
 const c = __LOGIN__;
 const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;
 for(const [name,value] of [['username',c.username],['password',c.password]]) {
   const input=document.querySelector('input[name="'+name+'"]'); if(!input) throw Error('Login field');
   setter.call(input,value); input.dispatchEvent(new Event('input',{bubbles:true})); input.dispatchEvent(new Event('change',{bubbles:true}));
 }
 const check=document.querySelector('[role="checkbox"]');
 if(check && check.getAttribute('aria-checked')!=='true') check.click();
 const button=[...document.querySelectorAll('button')].find(x=>x.innerText.trim()==='ACT 登录');
 if(!button) throw Error('Login button'); button.click(); return true;
})()
'@
        $null = Evaluate ($expression.Replace('__LOGIN__', $login))
        $secret = $null; $login = $null; $expression = $null
        Start-Sleep -Seconds 4
        $page = Evaluate '({origin:location.origin,path:location.pathname})'
        if ($page.origin -ne 'https://gpu.act.buaa.edu.cn' -or $page.path -eq '/auth') { throw 'Portal login did not complete.' }
        if ($page.path -ne $expected) {
            $null = Invoke-Cdp 'Page.navigate' @{url="https://gpu.act.buaa.edu.cn$expected`?tab=event"}
            Start-Sleep -Seconds 4
        }
    }
    $expression = @'
(async () => {
 if(location.origin!=='https://gpu.act.buaa.edu.cn' || location.pathname!==__PATH__) throw Error('Job mismatch');
 for(const dialog of document.querySelectorAll('[role="dialog"]')) {
  const close=[...dialog.querySelectorAll('button')].find(x=>x.getAttribute('aria-label')==='Close'||x.innerText.trim()==='Close');
  if(close) close.click();
 }
 await new Promise(r=>setTimeout(r,200));
 const text=document.body.innerText;
 const status=(text.match(/状态[:：]?\s*\n([^\n]+)/)||[])[1]||'unknown';
 const ssh=[...document.querySelectorAll('button')].find(x=>/SSH\s*连接/i.test(x.innerText));
 if(ssh&&!ssh.disabled) {ssh.click(); await new Promise(r=>setTimeout(r,2000));}
 const roots=[...document.querySelectorAll('[role="dialog"]')];
 const texts=roots.flatMap(root=>[root.innerText,...[...root.querySelectorAll('input,textarea,code,pre')].map(x=>x.type==='password'?'':(x.value||x.innerText||''))]);
 const commands=[...new Set(texts.flatMap(t=>t.split(/\r?\n/)).map(t=>t.trim()).filter(t=>/^ssh\s/.test(t)&&!/sshpass|password|passphrase|token/i.test(t)))];
 const endpoints=[...document.querySelectorAll('a[href^="ssh:"]')].map(a=>{const u=new URL(a.href);return {host:u.hostname,port:u.port,user:decodeURIComponent(u.username)};});
 return {job:__JOB__,status,sshAvailable:!!ssh,commands,endpoints};
})()
'@
    $result = Evaluate ($expression.Replace('__PATH__', ($expected | ConvertTo-Json -Compress)).Replace('__JOB__', ($Job | ConvertTo-Json -Compress)))
    $result | ConvertTo-Json -Depth 8 -Compress -EscapeHandling EscapeNonAscii
} finally {
    $socket.Dispose()
    $timeout.Dispose()
}
