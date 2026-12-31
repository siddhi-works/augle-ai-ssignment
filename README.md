# Run a training on your Kaggle account, from your terminal

Thank you for helping! You start one training with a few commands. It then runs on Kaggle's computers for about **10 hours**. Your own computer can be switched off, and nobody has to watch it.

**What is trained?** A small neural network learns to find people and things in photos, from zero, in four different ways. We want to know which way teaches it best. It uses only the public photos of COCO 2017.

## What you need

- A Kaggle account with a **verified phone number**: [kaggle.com/settings](https://www.kaggle.com/settings), *Phone Verification*. Without it, Kaggle gives no GPU.
- **10.5 free GPU hours** this week. Everybody gets about 30 per week, free of charge. New hours come every Saturday at 05:30 Indian time.
- **Python 3.11 or newer** on your computer: [python.org/downloads](https://www.python.org/downloads/). On Windows, tick *Add python.exe to PATH* during the installation.

On Mac and Linux, write `python3` instead of `python`.

## Steps

**1. Open a terminal.** Windows: Start menu, type `PowerShell`, Enter. Mac: open *Terminal*.

**2. Check Python.** It must say 3.11 or higher.

```
python --version
```

**3. Get this folder.**

```
git clone -b friends-training --single-branch https://github.com/siddhi-works/augle-ai-ssignment.git training
```

```
cd training
```

No git? [Download the ZIP file](https://github.com/siddhi-works/augle-ai-ssignment/archive/refs/heads/friends-training.zip), unpack it, open the folder that contains `run.py`, right-click inside it and choose *Open in Terminal*.

**4. Install the official Kaggle program.**

```
python -m pip install --upgrade kaggle
```

**5. Log in to your own Kaggle account.** A page opens in your browser. Log in there and allow it.

```
python -m kaggle auth login
```

**6. Check that everything is ready.** This starts nothing. The last lines must say `READY`.

```
python run.py check
```

**7. Start the training.** Do this only once. The `2` is the number of the training.

```
python run.py start 2
```

When it says `STARTED`, you can close the terminal and switch off the computer.

**8. Look once after 15 minutes.** This is the most important check. It must say `RUNNING`.

```
python run.py status 2
```

**9. After about 10 hours, download the result.** Go to the `training` folder in the terminal first.

```
python run.py status 2
```

```
python run.py get 2
```

This makes one file, `result_seed_2.zip`, about 100 to 200 MB. Please put it on Google Drive or something similar and send me the link. Done, thank you!

## If something goes wrong

| What you see | What to do |
|---|---|
| `python` is not found | Install Python again with *Add python.exe to PATH*, then open a new terminal. |
| `No module named kaggle` | Do step 4 again, with the same `python`. |
| `You are not logged in` | Do step 5 again. |
| `Not ready: the training needs 10.5 free GPU hours` | Wait for Saturday 05:30 Indian time, then do step 6 again. |
| `Please choose the accelerator GPU T4 x2` after 15 minutes | Your phone number is probably not verified. Verify it, then do step 7 again. |
| `WAITING for a free GPU` | Nothing. Kaggle starts it by itself. |
| `Finished trainings: 3 of 4`, or fewer | Do step 9 anyway and send the file. The rest can go on from there. |
| Anything else | Send me a photo of the terminal. |

**To stop it:** open [kaggle.com/code](https://www.kaggle.com/code), *Your Work*, the notebook `teach-a-detector-seed-2`, and stop the run there. A stopped run has used the hours until then.

## Good to know

- **Use only your own account,** and start it yourself. Never send anybody a password or a token, also not me. `run.py` does not read them, it uses the login from step 5.
- It makes one **private** notebook in your account. Only you can see it. You can delete it when I have the result.
- It costs nothing. It uses about 10 of your GPU hours of this week, so please do it only if you do not need them.
- Please do not change the files in `code`. All trainings must be the same, otherwise they cannot be compared.
- To log out of Kaggle on this computer afterwards: `python -m kaggle auth revoke`

## What the files do

| File | What it does |
|---|---|
| `run.py` | The four commands from above. It runs on your computer. |
| `code/run_plan.py` | Runs the four trainings one after the other. After an error it goes on from the last saved point. |
| `code/train_arm.py`, `code/loop.py`, `code/pretrain_v2.py` | One training: photos in, network out. It saves itself every 1,000 steps. |
| `code/detector_v2.py` | The network. |
| `code/targets.py` | The four ways of learning. |
| `code/mixed.py` | Pictures made of four photos, not used in this training. |
| `code/people.py`, `code/judge.py` | Count how many people are found. |
