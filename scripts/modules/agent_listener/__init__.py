# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The listener behind speaking to the chat: writes down what is said into the microphone.

It is a program of its own, not part of Blender: the speech recogniser sherpa-onnx with the model
Parakeet Ultra, which knows 25 European languages, set up once in ``~/BlenderAgent/listener``
(``setup``) and run by Blender's own Python beside Blender (``run``) while somebody speaks to it.
It needs no graphics card. What is said stays on this computer: nothing is sent anywhere, and no
sound is ever written to a file. The Chat tab of the ``agent_bridge`` add-on uses it.
"""
