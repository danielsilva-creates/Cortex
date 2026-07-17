# Local Network Setup

How to reach Cortex from other machines on the same local network once it's running
on the Mac Mini.

## 1. Find the Mac Mini's local IP address

On the Mac Mini:

```bash
ipconfig getifaddr en0   # Wi-Fi or primary Ethernet, typically en0
# or, to list all interfaces:
ifconfig | grep "inet " | grep -v 127.0.0.1
```

This gives you something like `192.168.1.42`.

## 2. Assign a static IP via macOS Network settings

1. Open **System Settings → Network**.
2. Select the active interface (Wi-Fi or Ethernet) → **Details...**.
3. Go to **TCP/IP** and set **Configure IPv4** to **Manually**.
4. Enter an IP address outside your router's DHCP range (e.g. `192.168.1.200`),
   the same **Subnet Mask** your router uses (usually `255.255.255.0`), and your
   **Router** address (e.g. `192.168.1.1`).
5. Apply, then confirm connectivity (`ping 8.8.8.8`, `ping google.com`).

Static IPs set this way survive reboots but can conflict with DHCP-assigned addresses
if the router doesn't know to avoid them — see the DHCP reservation option below for
a more robust alternative.

## 3. Set a DHCP reservation on the router (recommended over a static IP)

Steps vary by router, but the general flow is:

1. Log into the router's admin page (commonly `192.168.1.1` or `192.168.0.1`).
2. Find **DHCP Reservation**, **Address Reservation**, or **Static Leases**
   (often under LAN or DHCP settings).
3. Locate the Mac Mini in the connected-devices list by its MAC address
   (find it on the Mac Mini via **System Settings → Network → Details → Hardware**).
4. Reserve a fixed IP for that MAC address (e.g. `192.168.1.42`).
5. Reboot the Mac Mini's network interface (or the whole machine) so it picks up
   the reserved lease.

This keeps the IP stable without manually configuring the Mac Mini itself.

## 4. Add a `/etc/hosts` entry on client machines

So other machines can reach Cortex at `http://cortex.local:8000` instead of the raw
IP, add an entry on each client:

**macOS / Linux:**

```bash
sudo nano /etc/hosts
# add this line, using the Mac Mini's actual IP:
192.168.1.42   cortex.local
```

**Windows:**

Edit `C:\Windows\System32\drivers\etc\hosts` as Administrator and add the same line.

After saving, verify with:

```bash
ping cortex.local
curl http://cortex.local:8000/health
```

> Note: macOS Bonjour would normally resolve a real `.local` mDNS name automatically,
> but `cortex.local` here is just a hosts-file alias pointing at the reserved IP —
> it must be added on every client that needs it.

## Authenticating requests

All routes except `/health` require an `X-API-Key` header matching the `API_KEY`
value set in `.env` on the server. Example:

```bash
curl http://cortex.local:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key-here" \
  -d '{"question": "What is the rated voltage of the AisleCop safety gate?"}'
```
