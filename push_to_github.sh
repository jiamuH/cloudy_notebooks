#!/bin/bash
# Script to push local repository to GitHub
# Run this after creating the repository on GitHub

REPO_NAME="cloudy_notebooks"  # Change this if your repo has a different name
GITHUB_USER="jiamuH"

echo "Setting up remote repository..."
git remote add origin https://github.com/${GITHUB_USER}/${REPO_NAME}.git 2>/dev/null || \
    git remote set-url origin https://github.com/${GITHUB_USER}/${REPO_NAME}.git

echo "Ensuring we're on main branch..."
git branch -M main

echo "Pushing to GitHub..."
git push -u origin main

echo ""
echo "Done! Your repository is now on GitHub:"
echo "https://github.com/${GITHUB_USER}/${REPO_NAME}"
