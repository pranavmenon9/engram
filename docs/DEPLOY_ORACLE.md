# Deploying Engram on an Oracle Cloud "Always Free" server

Result: Engram at `https://<your-name>.duckdns.org`, always on, with a permanent disk, so accounts,
documents and memories survive restarts. Cost: $0.

Oracle's console menus get renamed from time to time. If a label below differs slightly, look for
the closest match. The commands on the server do not change.

## What you need first
- An Oracle Cloud account (sign-up asks for a credit or debit card to verify your identity; the
  Always Free resources are not charged).
- Your Groq API key (and optionally a Tavily key) from your local `.env`.
- A free DuckDNS name (step 7), so the site gets HTTPS.

## 1. Create the account
1. Go to https://www.oracle.com/cloud/free/ and click **Start for free**.
2. Pick your **home region** carefully: it cannot be changed later, and Always Free servers can
   run out of stock in busy regions. Mumbai or a nearby region is fine; if later you see
   "Out of host capacity" (step 2), that region is full right now.

## 2. Create the server (VM)
1. Menu (top left) -> **Compute** -> **Instances** -> **Create instance**.
2. Name: `engram`.
3. **Image**: click *Change image* -> **Canonical Ubuntu 22.04**.
4. **Shape**: click *Change shape* -> **Ampere** -> **VM.Standard.A1.Flex**.
   Set **4 OCPU and 24 GB memory** (the free limit; Engram needs about 3 GB, so 2 OCPU / 12 GB also works).
5. **Networking**: keep the defaults and make sure **Assign a public IPv4 address** is on.
6. **SSH keys**: choose *Generate a key pair for me* and **download the private key**. Keep it safe
   (it is your only way in). Move it to a folder such as `C:\Users\Sangeeta\.ssh\oracle.key`.
7. **Boot volume**: tick *Specify a custom boot volume size* and use **100 GB** (the free allowance is 200 GB total).
8. Click **Create**. When the status is **Running**, copy the **Public IP address**.

If you get **"Out of host capacity"**: try again in an hour or at night, choose another
*Availability domain* in the same screen, or lower the shape to 2 OCPU / 12 GB. Keep trying; this is
common and usually clears within a day or two. The small AMD "Micro" free server (1 GB) is too small for Engram.

## 3. Open the web ports
1. On the instance page click the **subnet** link -> the **Default Security List** -> **Add Ingress Rules**.
2. Add two rules: Source CIDR `0.0.0.0/0`, IP protocol **TCP**, destination port **80**; and the same with port **443**.

## 4. Log in to the server
In PowerShell on your laptop (replace the path and IP):
```powershell
ssh -i C:\Users\Sangeeta\.ssh\oracle.key ubuntu@YOUR_PUBLIC_IP
```
Type `yes` the first time. If Windows says the key file permissions are too open, right-click the
key -> Properties -> Security -> Advanced, disable inheritance, and keep only your own user.

## 5. Open the ports inside Ubuntu too
Oracle's Ubuntu image blocks ports with its own firewall as well. On the server:
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo apt-get update && sudo apt-get install -y iptables-persistent   # answer Yes to both questions
sudo netfilter-persistent save
```

## 6. Install Docker and add a safety swap file
```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
exit
```
Then log in again with the same `ssh` command (this makes the Docker permission take effect) and check:
```bash
docker --version && docker compose version
```

## 7. Get a free domain name (needed for HTTPS)
1. Go to https://www.duckdns.org and sign in (GitHub or Google).
2. Type a name, for example `engram-pranav`, click **add domain**.
3. In the **current ip** box, paste your server's public IP and click **update ip**.
4. Your address is `engram-pranav.duckdns.org`.

## 8. Get the code and configure it
```bash
git clone https://github.com/pranavmenon9/engram.git
cd engram
cp .env.example .env
nano .env
```
In `nano`, set these lines (use the arrow keys; save with Ctrl+O, Enter, then exit with Ctrl+X):
- `GROQ_API_KEY=` your key
- `TAVILY_API_KEY=` your key (optional)
- `JWT_SECRET=` a long random value: run `openssl rand -hex 32` in another terminal and paste the output
- `DOMAIN=` your DuckDNS name, for example `engram-pranav.duckdns.org` (remove the `#` at the start of that line)
- `DAILY_QUESTION_LIMIT=20` (questions per user per day; lower it if several people will test)

Never commit `.env`; it is already git-ignored.

## 9. Start it
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```
The first build downloads PyTorch and the models: roughly 15 to 30 minutes on this server. Check progress with:
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f api
```
(Ctrl+C stops following the log; it does not stop the app.)

## 10. Try it
Open `https://engram-pranav.duckdns.org` (your name). The first visit can take a minute while Caddy
gets the HTTPS certificate. Create an account, upload a file, ask a question. The first question after
a restart is slower because the models load.

## Everyday use
- **Update after a code change** (on the server): `cd engram && git pull && docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build`
- **Restart:** the containers restart on their own after a reboot (`restart: unless-stopped`).
- **Back up your data** (accounts, uploads, history): 
  ```bash
  docker run --rm -v engram_app_data:/d -v "$PWD":/b alpine tar czf /b/app_data.tgz -C /d .
  docker run --rm -v engram_qdrant_data:/d -v "$PWD":/b alpine tar czf /b/qdrant_data.tgz -C /d .
  ```
  Then copy both files to your laptop with `scp`.
- **If the site does not load:** `docker compose ... ps` should show every service Up; check ports 80/443 in
  both places (steps 3 and 5) and that DuckDNS shows the right IP.

## Honest risks
- **Capacity:** Oracle may have no free ARM servers in your region when you try (see step 2).
- **Idle reclaim:** Oracle's policy lets it reclaim Always Free servers that stay almost completely idle
  for a long time. Check Oracle's current rules; keep a backup so you can rebuild in under an hour.
- **ARM:** this server is ARM (aarch64). The same Docker image is built and tested on x86 in CI;
  the ARM build has not been run by me, so the first build here is the real test. Report any error text.
- **Shared Groq budget:** the daily per-user cap protects it but does not remove it; a very busy day
  can still hit the free Groq limit, and the app then shows a clear "quota used up, try later" message.
