"""Sentence parts for the judge's rows about a value that no word names.

"I copied X from the console" may well hold a key, so the value stays a secret. "I copied
commit X from the console" says what X is, so the value is harmless. {v} takes the value,
with or without a name before it. The parts are combined, so no single sentence decides.
"""

ENGLISH_WHO = [
    "I",
    "We",
    "She",
    "He",
    "They",
    "The vendor",
    "My colleague",
    "Support",
    "Ops",
    "The contractor",
    "Dana",
    "The client",
]
ENGLISH_ACTS = [
    "copied {v}", "pasted {v}", "sent {v}", "shared {v}", "typed {v}", "saved {v}", "wrote down {v}", "rotated {v}",
    "received {v}", "entered {v}", "forwarded {v}", "posted {v}", "found {v}", "left {v}", "used {v}", "moved {v}",
    "exposed {v}", "picked {v}", "stored {v}", "uploaded {v}", "read out {v}", "printed {v}", "got {v}", "kept {v}",
]  # fmt: skip
ENGLISH_WHERE = [
    "from the dashboard", "into the chat", "by email", "in the shared doc", "on the settings page", "in a ticket",
    "over the phone", "from the portal", "into the form", "in the env file", "on the wiki", "in the notes app",
    "from the welcome mail", "into the shell", "on the test server", "in the channel", "from the setup wizard",
    "with the whole team", "in a screenshot", "on the whiteboard", "for the demo", "for the new laptop", "",
]  # fmt: skip
ENGLISH_WHEN = [
    "today", "last week", "an hour ago", "on Monday", "by accident", "before lunch", "earlier", "at the meeting",
    "during setup", "just now", "two days ago", "again", "",
]  # fmt: skip
ENGLISH_WHOLE = [
    "Can you check whether {v} still works?",
    "Does {v} work for you?",
    "{v} stopped working, please send another.",
    "{v} is still active, turn it off.",
    "{v} is what the server expects.",
    "{v} should get you in.",
    "{v} expires at the end of the month.",
    "{v} was shown to me a single time.",
    "The page displays {v} once and then hides it.",
    "The screen printed {v} and nothing else.",
    "The console now shows {v}.",
    "The wizard returned {v}, write it down.",
    "Never push {v} to git.",
    "Please don't paste {v} in public.",
    "Remove {v} from the repo before you merge.",
    "Keep {v} private.",
    "Don't share {v} with anyone.",
    "Swap {v} for a fresh one.",
    "Log in with {v}.",
    "Sign in using {v} and change it afterwards.",
    "Connect with {v} first.",
    "Set it to {v} and restart.",
    "Change it to {v} please.",
    "It is {v} now.",
    "It used to be {v}.",
    "mine is {v}",
    "this one: {v}",
    "here you go {v}",
    "try {v}",
    "use {v} for now",
    "ok {v} it is",
    "Yours will be {v} from tomorrow.",
    "The one for prod is {v}.",
    "The old one was {v}, the new one comes later.",
    "We rely on {v} everywhere.",
    "Production runs with {v}.",
    "We hardcoded {v} in three places.",
    "The script still has {v} in it.",
    "Somebody leaked {v}.",
    "Revoke {v} today.",
    "Send {v} with every request.",
    "Pass {v} as the second argument.",
]
CHINESE_WHO = ["我", "同事", "客戶", "他", "她", "廠商", "工程師", "主管"]
CHINESE_WHEN = ["昨天", "剛剛", "上週", "今天早上", "不小心", "會議中", ""]
CHINESE_ACTS = [
    "從網站複製了 {v}", "把 {v} 貼到聊天室", "用信件寄了 {v}", "在文件裡寫了 {v}", "收到 {v}", "把 {v} 存在筆記裡",
    "換成了 {v}", "輸入了 {v}", "把 {v} 給了廠商", "在截圖裡露出 {v}", "把 {v} 寫死在程式裡", "拿到 {v}",
]  # fmt: skip
CHINESE_WHOLE = [
    "請改用 {v}",
    "{v} 還能用嗎？",
    "{v} 不能用了，請再給我一組。",
    "畫面只會顯示 {v} 一次。",
    "不要把 {v} 推上去。",
    "用 {v} 就可以進去了",
    "正式環境用的是 {v}",
    "我的是 {v}",
    "給你 {v}，用完請換掉。",
    "請把 {v} 收好。",
]
OTHER_WHOLE = [
    "{v} を使ってください。",
    "昨日 {v} をコピーしました。",
    "新しいのは {v} です。",
    "Usa {v} hasta mañana.",
    "Ayer copié {v} de la consola.",
    "Nimm bitte {v} und ändere es danach.",
    "Utilise {v} pour le moment.",
    "{v} 를 사용하세요.",
]
CHINESE_IDS = ["提交", "請求編號", "工作編號", "映像檔", "檔案編號", "追蹤編號", "校驗碼", "版本", "訂單編號", "工單"]
OTHER_IDS = ["commit", "build", "request ID", "trace ID", "checksum"]
WRAPS = ["{v}", "{v}", "{v}", "{v}", "`{v}`", '"{v}"', "'{v}'", "({v})"]

# An ID's name {n} that stands near the value and does not name it. The value stays in doubt.
CLAUSES_BEFORE = [
    "After the {n} changed, ",
    "Once the {n} was ready, ",
    "The {n} failed, so ",
    "While the {n} was open, ",
    "To restore the {n}, ",
    "About the {n}: ",
    "The {n} is separate. ",
    "No {n} yet. ",
]
CLAUSES_AFTER = [
    " Then I looked at the {n}.",
    " The {n} is fine.",
    " That fixed every {n}.",
    " Please check the {n} too.",
    " It has nothing to do with the {n}.",
    " The {n} comes later.",
]
