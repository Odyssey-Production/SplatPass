SplatPass for Windows
=====================

It turns one video shot into compositing passes: EXR files and an animated camera.

What you need
-------------
- Windows 10 or 11 with an NVIDIA graphics card, and an NVIDIA driver 528.33 or newer.
- About 10 GB of free space, and an internet connection for the first start.

Install
-------
1. Right-click the zip, "Properties", tick "Unblock" if the box is there, "OK".
2. Unzip it to a folder of yours with a short path, for example C:\SplatPass or D:\SplatPass.
   Not in "Program Files".

Use
---
Drop a video, or a folder of pictures, on SplatPass.bat.

The first time, it downloads about 3.8 GB (mostly PyTorch) and takes about 8 GB in its own folder.
If the download is cut, drop the video again: what was downloaded completely is kept.

The passes and the camera are written beside your video, in a folder named <video name>_passes.
A shot takes several minutes. You can close the window and drop the video again later: the steps
that were finished are not done again.

Windows may warn you
--------------------
The files are not signed. If Windows shows "Windows protected your PC", click "More info", then
"Run anyway". If it shows "Open File - Security Warning", click "Run".

If something does not work
--------------------------
Double-click check.bat: it names what the computer misses. The last lines of the window say what
went wrong.

Remove
------
Delete the SplatPass folder. Nothing else was installed.

Licences of everything in this folder: the "licences" folder and CREDITS.md.
