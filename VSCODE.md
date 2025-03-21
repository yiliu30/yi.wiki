# Jump Jump SSH
```bash
# Jump box with public IP address
Host jump-box
    HostName 52.179.157.97
    User sana
    IdentityFile ~/.ssh/jumpbox

# Target machine with private IP address
Host target-box
    HostName <IP address of target>
    User sana
    IdentityFile ~/.ssh/target
    ProxyCommand ssh -q -W %h:%p jump-box
```
- https://code.visualstudio.com/blogs/2019/10/03/remote-ssh-tips-and-tricks#_proxycommand


### Save pwd
https://stackoverflow.com/a/72650548

### Python Inlay Hints
![image](https://github.com/user-attachments/assets/f7a2654b-8736-42d4-ab8a-d09d7200301d)