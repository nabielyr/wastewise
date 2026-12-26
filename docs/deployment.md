# Deploying the dashboard

The dashboard runs on [Streamlit Community Cloud](https://share.streamlit.io), which is free for public
repositories and redeploys after every push to `main`.

## Create the app

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository.
2. Choose **Create app** and deploy from GitHub.
3. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `nabielyr/wastewise` |
   | Branch | `main` |
   | Main file path | `app/Home.py` |
   | Python version (advanced settings) | 3.12 |

4. Deploy. No secrets are needed.

## What it uses

- `requirements.txt`: only the five packages the dashboard needs, not the modeling packages.
- `.streamlit/config.toml`: theme, and settings that hide developer tools and tracebacks from visitors.
- `data/app/`: about 4 MB of exported results. The app never downloads data or trains a model.

`app/components/bootstrap.py` adds `src/` to the import path, so the `wastewise` package does not have to be
installed.

## Check after deploying

- Open a page through its direct link, for example `/overview`. The menu and language switch must be there.
- Switch the language and move to another page. The choice must stay.
- In the simulator, LightGBM at 95% demand served must show 59.8% less waste than last week's orders.
- Open it on a phone.

## Limits

- **Memory**: Community Cloud lists 690 MB as the minimum and 2.7 GB as the maximum per app
  ([limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)). Measured locally on
  Windows, the dashboard used 243 MB after opening every page and 324 MB with three visitors at once.
- **Sleep**: apps without traffic for 12 hours go to sleep. The next visitor has to wake the app and wait for it
  to start.

## Update the published results

```bash
make pipeline        # or "make app-data" if only the export changed
git add data/app reports
git commit -m "data: refresh dashboard artifacts"
git push
```

## If something goes wrong

- **The build fails**: open the log under **Manage app**. Check that Python 3.12 is selected.
- **"The data for this page is not available yet"**: a file in `data/app/` is missing. Run `make app-data` and
  commit the result.
- **A page shows a generic error**: the full traceback is in the log. To see it in the browser while developing,
  run `streamlit run app/Home.py --client.showErrorDetails full`.
