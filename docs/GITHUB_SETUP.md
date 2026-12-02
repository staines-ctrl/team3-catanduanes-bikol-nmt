# Team 3 GitHub publishing steps (Windows)

**First make a PRIVATE repository**, because corpus publication permissions have not yet been independently confirmed.

1. Sign into https://github.com and open https://github.com/new.
2. Repository name: `team3-catanduanes-bikol-nmt`. Description: `ByT5-LoRA Virac–Pandan NMT capstone, Team 3`. Choose **Private** and **do not** initialize with a GitHub README, license, or `.gitignore` (already included).
3. Extract `Team3_GitHub_Ready_Final.zip` to a normal folder (avoid nested duplicate folder names). Open the project folder, click the Explorer address bar, type `powershell` and press Enter.
4. If necessary install Git for Windows: https://git-scm.com/download/win. Check `git --version`.
5. Before uploading, verify the data sharing rights and inspect `git status` and `git diff --cached --stat`. In PowerShell:

```powershell
git init -b main
git add .
git status
git commit -m "Add Team 3 Catanduanes NMT capstone code, data and results"
git remote add origin https://github.com/YOUR_USERNAME/team3-catanduanes-bikol-nmt.git
git push -u origin main
```

Replace YOUR_USERNAME with your real GitHub username. Authenticate when Git prompts; do not put a password or token into files. For an existing repository with genuine commit history, **do not reinitialize it**: copy missing assets there and commit real changes preserving its history.
6. Invite Vincent Anthony Vargas in **Settings → Collaborators → Add people** using his GitHub username. Invite the instructor to private repo access if required.
7. After confirming that your saved adapter is the **selected continuation Epoch 3** adapter, use GitHub → **Releases → Draft a new release**, tag `v1.0-model`, and upload the adapter ZIP as an asset (not in Git commit history). Update README and Word report with the release URL. A 50 MB asset is supported by GitHub Releases.
8. Revisit GitHub repository in a browser while signed out; private repos will not open anonymously. Verify the instructor's invited account can open the repo. If contributor permissions allow, you may instead make it public.
9. Test README on a *fresh clone* using `git clone <your-url>`; run the data replay and `python train.py --check-data`. Test `main.py` with your adapter on your machine.
10. Copy genuine commit history with `git log --date=short --pretty=format:"%ad %h %s"` and populate Appendix B. Upload the updated Word report separately to LMS and paste repo URL into the submission textbox. Save the LMS confirmation screenshot.

**Never invent earlier dates/commits**. Historic notebooks in this release are earlier files, but their inclusion in one new commit does not manufacture earlier Git development history. Confirm with instructor if an ongoing history is strictly required.
