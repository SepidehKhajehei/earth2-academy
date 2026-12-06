# Getting Started on Brev

You will run the Earth2Academy notebooks on your own NVIDIA H100 GPU in the
cloud, through NVIDIA Brev. Setup takes about 5 minutes of clicking, then
about 20 minutes of waiting while the environment installs.

Before you start, have:

- A web browser and an email address you can check
- The coupon code from your instructor (it pays for the GPU time)
- The link to the Earth2Academy launchable (the ready-made Brev template for
  this course), from your instructor

## Step 1: Create a Brev account

Brev uses an NVIDIA account to sign in. If you already have one (for example
from NGC or the NVIDIA Developer Program), use it.

1. Go to [brev.nvidia.com](https://brev.nvidia.com) and click **Sign up** (or
   **Log in** if you have an NVIDIA account).
2. Enter your email address and follow the prompts to create your NVIDIA
   account.
3. Open the verification email and click the link to confirm your address.
4. Back in Brev, finish the welcome steps. If Brev asks you to name an
   organization, any name works (for example, your name).

You are done when you see the Brev console with the **Compute** and
**Launchables** tabs at the top.

## Step 2: Add your coupon code

Redeem the coupon before you deploy. Without credits, Brev will ask for a
credit card when you deploy.

1. In the Brev console, click your profile or organization name in the
   top-right corner and open **Billing**.
2. Find **Redeem code** (sometimes labelled **Redeem coupon** or **Add
   credits**).
3. Paste the coupon code from your instructor and click **Redeem**.
4. Check that the credit balance on the Billing page went up.

!!! note

    The credits belong to the organization you are in when you redeem. If you
    have more than one organization, redeem and deploy in the same one.

## Step 3: Deploy the launchable

The launchable is a ready-made template: an H100 GPU with all the course
software. One click creates your own copy.

1. Open the Earth2Academy launchable while signed in to Brev.
2. Leave every setting as it is (1x H100, Docker Compose, the secure link on
   port 8888).
3. Click **Deploy Launchable**.
4. Click **Go to Instance Page**. This page shows your instance's status and
   the link to the notebooks. Keep it open.

## Step 4: Wait about 20 minutes

Plan for 20 minutes from clicking Deploy to an open notebook. Most of it is a
one-time software install inside your instance.

| Stage | What you see on the instance page | Roughly |
|---|---|---|
| GPU is reserved and started | Status: Deploying / Starting | 3 to 5 min |
| Course software installs | Status: Running; the notebook link shows Error 503 | 12 to 15 min |
| JupyterLab starts | The notebook link opens JupyterLab | ready at about 20 min |

!!! note

    During the install, the notebook link shows an error page such as
    **Error 503: Web Server is down**. That is expected. Wait a few minutes
    and refresh.

    Brev may label the build **Build failed** even though everything is fine.
    If the notebook link opens, ignore that label.

## Step 5: Open the notebooks

Open JupyterLab from the instance page; no password or token is needed.

1. On the instance page, click the main notebook button. Or open the
   **Access** tab and click the secure link (it looks like
   `https://earth2academy-1-xxxx.brevlab.com`).
2. If Brev asks you to log in, use the same account as Step 1.
3. JupyterLab opens with two folders:
    - `stormcast/`: the StormCast training lab, for the morning session.
      Start with `01-training.ipynb`, then `02-inference.ipynb`.
    - `earth2studio/`: notebooks 1 to 4 (Earth2Studio), for the afternoon
      session. Open `01-welcome-and-introduction.ipynb` to start.
4. Check the kernel name in the top-right corner of a notebook:
    - StormCast notebooks use **StormCast (PhysicsNeMo 1.3)**. If a StormCast
      notebook shows another kernel, click the kernel name and switch.
    - Earth2Studio notebooks use **Python 3 (ipykernel)**.

Run cells with **Shift + Enter**. Your work is saved on the instance until you
delete it.

Run the notebooks of a session in order: later notebooks read what earlier
ones save. When you finish a notebook, shut down its kernel (**Kernel** >
**Shut Down Kernel**) before opening the next one, so the GPU memory is free.

## If something goes wrong

| Problem | What to do |
|---|---|
| Error 503 on the notebook link | The install is still running. Wait 5 minutes and refresh. Still 503 after 30 minutes: tell your instructor. |
| Brev asks for a credit card | The coupon was not redeemed, or was redeemed in a different organization. Repeat Step 2. |
| "Build failed" on the instance page | Try the notebook link anyway; it usually works. |
| No GPU available to deploy | Try again in a few minutes, or ask your instructor. |
| A StormCast cell fails on import | Switch the kernel to **StormCast (PhysicsNeMo 1.3)**. |

## When you finish: delete your instance

Please delete your instance at the end of your last session. If you attend
both the morning and the afternoon session, keep it running over lunch and
delete it after the afternoon. Deleting frees the GPU for other people, and a
running H100 uses your credits every hour, even when idle.

1. Download anything you want to keep (right-click a file in JupyterLab and
   choose **Download**).
2. Go to the instance page in the Brev console.
3. Click **Delete** and confirm.

Check the **Compute** tab afterward: your instance should no longer be listed.
