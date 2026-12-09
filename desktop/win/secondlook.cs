using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace SecondLookLauncher
{
    static partial class Config
    {
        // Optional build-time generated ControlUrl.g.cs may set BuiltControlUrl.
        internal static string BuiltControlUrl = "";
    }

    static class Program
    {
        private static string ConfigPath()
        {
            string appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            return Path.Combine(Path.Combine(appData, "SecondLook"), "control_url.txt");
        }

        private static string LoadSavedUrl()
        {
            try
            {
                string path = ConfigPath();
                if (File.Exists(path))
                {
                    return (File.ReadAllText(path) ?? "").Trim();
                }
            }
            catch
            {
            }
            return "";
        }

        private static void SaveUrl(string url)
        {
            string path = ConfigPath();
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }
            File.WriteAllText(path, url.Trim() + Environment.NewLine);
        }

        private static string PromptForUrl(string initial)
        {
            using (Form form = new Form())
            {
                form.Text = "SecondLook Server URL";
                form.FormBorderStyle = FormBorderStyle.FixedDialog;
                form.StartPosition = FormStartPosition.CenterScreen;
                form.MinimizeBox = false;
                form.MaximizeBox = false;
                form.ClientSize = new Size(460, 140);

                Label label = new Label();
                label.Text = "Enter your SecondLook control server URL (https://...):";
                label.SetBounds(14, 14, 432, 22);

                TextBox box = new TextBox();
                box.Text = string.IsNullOrWhiteSpace(initial) ? "https://" : initial;
                box.SetBounds(14, 42, 432, 24);

                Button ok = new Button();
                ok.Text = "Save && Launch";
                ok.DialogResult = DialogResult.OK;
                ok.SetBounds(256, 86, 110, 32);

                Button cancel = new Button();
                cancel.Text = "Cancel";
                cancel.DialogResult = DialogResult.Cancel;
                cancel.SetBounds(374, 86, 72, 32);

                form.Controls.AddRange(new Control[] { label, box, ok, cancel });
                form.AcceptButton = ok;
                form.CancelButton = cancel;

                if (form.ShowDialog() == DialogResult.OK)
                {
                    return (box.Text ?? "").Trim();
                }
                return "";
            }
        }

        [STAThread]
        static void Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool forceConfig = false;
            if (args != null)
            {
                foreach (string a in args)
                {
                    if (string.Equals(a, "--configure", StringComparison.OrdinalIgnoreCase))
                    {
                        forceConfig = true;
                    }
                }
            }

            string url = Environment.GetEnvironmentVariable("LV_CONTROL_URL");
            if (string.IsNullOrWhiteSpace(url))
            {
                url = LoadSavedUrl();
            }
            if (string.IsNullOrWhiteSpace(url))
            {
                url = Config.BuiltControlUrl;
            }
            url = (url ?? "").Trim();

            if (forceConfig || !url.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                string entered = PromptForUrl(url);
                if (string.IsNullOrWhiteSpace(entered))
                {
                    return;
                }
                if (!entered.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
                {
                    MessageBox.Show(
                        "Server URL must start with https://",
                        "SecondLook",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error);
                    Environment.Exit(1);
                    return;
                }
                SaveUrl(entered);
                url = entered;
            }

            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string pf = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
            string pf86 = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86);

            string[] candidates = new[]
            {
                Path.Combine(pf86, @"Microsoft\Edge\Application\msedge.exe"),
                Path.Combine(pf, @"Microsoft\Edge\Application\msedge.exe"),
                Path.Combine(pf, @"Google\Chrome\Application\chrome.exe"),
                Path.Combine(pf86, @"Google\Chrome\Application\chrome.exe"),
                Path.Combine(localApp, @"Google\Chrome\Application\chrome.exe"),
                Path.Combine(pf, @"BraveSoftware\Brave-Browser\Application\brave.exe"),
                Path.Combine(localApp, @"BraveSoftware\Brave-Browser\Application\brave.exe"),
            };

            foreach (string exe in candidates)
            {
                if (!string.IsNullOrEmpty(exe) && File.Exists(exe))
                {
                    try
                    {
                        Process.Start(new ProcessStartInfo
                        {
                            FileName = exe,
                            Arguments = "--app=\"" + url + "\"",
                            UseShellExecute = false
                        });
                        return;
                    }
                    catch
                    {
                    }
                }
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = url,
                UseShellExecute = true
            });
        }
    }
}
